"""
agent_executor.py

Executes an action plan produced by the Action Planner.
Each step is a natural-language description of what to find,
resolved via a Tavily web search.
The executor collects all search results and feeds them to Qwen2.5-3B
to synthesise a final answer.

Usage (standalone test):
    python agent_executor.py \
        --query "Who won the 2023 KBO MVP?" \
        --plan  'Find the 2023 KBO regular season MVP' \
                'Find the team that player plays for'
"""

import os
import re
import json
import argparse
from typing import Optional

from tavily import TavilyClient
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


# ─────────────────────────── configuration ──────────────────────────

EXECUTOR_MODEL     = "Qwen/Qwen2.5-3B-Instruct"
MAX_SEARCH_RESULTS = 3        # Tavily snippets per query
MAX_NEW_TOKENS     = 512      # executor answer generation budget
DEVICE             = "cuda" if torch.cuda.is_available() else "cpu"

# Regex to parse a single plan step from raw text ("Step N: <description>")
_STEP_RE = re.compile(r'Step\s+\d+:\s*(.+)', re.IGNORECASE)


# ──────────────────────────── web_search ────────────────────────────

class WebSearchTool:
    """Thin wrapper around Tavily search."""

    def __init__(self, api_key: Optional[str] = None):
        key = api_key or os.environ.get("TAVILY_API_KEY")
        if not key:
            raise EnvironmentError(
                "Tavily API key not found. "
                "Set TAVILY_API_KEY env variable or pass api_key=..."
            )
        self.client = TavilyClient(api_key=key)

    def search(self, query: str, max_results: int = MAX_SEARCH_RESULTS) -> str:
        """Run a Tavily search and return a formatted string of snippets."""
        try:
            response = self.client.search(
                query=query,
                max_results=max_results,
                search_depth="basic",
                include_answer=True,
            )
        except Exception as e:
            return f"[Search failed: {e}]"

        lines = []
        if response.get("answer"):
            lines.append(f"Summary: {response['answer']}")

        for i, result in enumerate(response.get("results", []), 1):
            title   = result.get("title", "")
            snippet = result.get("content", "")
            url     = result.get("url", "")
            lines.append(f"[{i}] {title}\n    {snippet}\n    Source: {url}")

        return "\n\n".join(lines) if lines else "[No results found]"


# ─────────────────────────── plan parsing ───────────────────────────

def parse_plan(plan) -> list:
    """
    Accept either:
      - a list of strings  ["Find the 2023 KBO regular season MVP", ...]
      - a raw text block   "Step 1: Find ...\nStep 2: Find ..."
    Returns a list of search query strings.
    """
    if isinstance(plan, list):
        raw_steps = plan
    else:
        raw_steps = [l.strip() for l in plan.strip().splitlines() if l.strip()]

    queries = []
    for step in raw_steps:
        m = _STEP_RE.search(step)
        if m:
            queries.append(m.group(1).strip())
        else:
            queries.append(step.strip())
    return queries


# ────────────────────────── answer synthesis ────────────────────────

class AnswerSynthesiser:
    """
    Uses Qwen2.5-3B-Instruct to produce a final answer
    from the aggregated search results.
    """

    def __init__(self, model_name: str = EXECUTOR_MODEL):
        print(f"[Executor] Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.generation_config.temperature = None
        self.model.generation_config.top_p = None
        self.model.generation_config.top_k = None
        self.model.eval()

    def synthesise(self, query: str, search_results: list) -> str:
        """search_results: [{"step": int, "query": str, "result": str}, ...]"""
        context_parts = []
        for r in search_results:
            context_parts.append(
                f"--- Search {r['step']}: {r['query']} ---\n{r['result']}"
            )
        context = "\n\n".join(context_parts)

        prompt = (
            "You are a helpful assistant. "
            "Use the following web search results to answer the question.\n\n"
            f"{context}\n\n"
            f"Question: {query}\n\n"
            "Answer concisely based only on the search results above:"
        )

        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([text], return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated = outputs[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()


# ──────────────────────────── executor ──────────────────────────────

class AgentExecutor:
    """
    Runs an action plan step-by-step:
      1. Parse plan -> list of search queries
      2. Call web_search for each query
      3. Feed all results to the answer synthesiser
    """

    def __init__(
        self,
        tavily_api_key: Optional[str] = None,
        model_name: str = EXECUTOR_MODEL,
        verbose: bool = True,
    ):
        self.search_tool = WebSearchTool(api_key=tavily_api_key)
        self.synthesiser  = AnswerSynthesiser(model_name=model_name)
        self.verbose       = verbose

    def run(self, query: str, plan) -> dict:
        """
        Execute plan and return:
        {
            "query":          str,
            "plan":           [str, ...],
            "search_results": [{"step": int, "query": str, "result": str}, ...],
            "final_answer":   str,
        }
        """
        queries = parse_plan(plan)
        search_results = []

        if self.verbose:
            print(f"\n[Executor] Query   : {query}")
            print(f"[Executor] Steps   : {len(queries)}")

        for i, q in enumerate(queries, 1):
            if self.verbose:
                print(f'[Executor] Step {i}/{len(queries)}: web_search("{q}")')
            result = self.search_tool.search(q)
            search_results.append({"step": i, "query": q, "result": result})
            if self.verbose:
                preview = result.replace("\n", " ")[:200]
                print(f"           Result  : {preview}...")

        if self.verbose:
            print("[Executor] Synthesising final answer...")

        answer = self.synthesiser.synthesise(query, search_results)

        if self.verbose:
            print(f"[Executor] Answer  : {answer}\n")

        return {
            "query":          query,
            "plan":           queries,
            "search_results": search_results,
            "final_answer":   answer,
        }


# ──────────────────────────────── CLI ───────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run AgentExecutor on a single query.")
    parser.add_argument("--query",       required=True, help="User query")
    parser.add_argument("--plan",        required=True, nargs="+",
                        help="Plan steps e.g. 'Find the 2023 KBO regular season MVP'")
    parser.add_argument("--tavily_key",  default=None,  help="Tavily API key")
    parser.add_argument("--model",       default=EXECUTOR_MODEL)
    parser.add_argument("--output",      default=None,  help="Save result to JSON")
    args = parser.parse_args()

    executor = AgentExecutor(
        tavily_api_key=args.tavily_key,
        model_name=args.model,
        verbose=True,
    )
    result = executor.run(query=args.query, plan=args.plan)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"[Executor] Result saved to {args.output}")


if __name__ == "__main__":
    main()
