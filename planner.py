"""
planner.py

Action Planner that generates a step-by-step web_search plan
for a given user query.

Supports two modes:
  - base      : plain Qwen2.5-3B-Instruct (no fine-tuning)
  - finetuned : Qwen2.5-3B + QLoRA adapter trained with train.py

Usage (standalone test):
    python planner.py \
        --query "Compare 2023 KBO MVP and Korean Series MVP stats" \
        --mode finetuned \
        --adapter checkpoints/planner
"""

import re
import argparse
from typing import Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel


# ─────────────────────────── configuration ──────────────────────────

BASE_MODEL     = "Qwen/Qwen2.5-3B-Instruct"
MAX_NEW_TOKENS = 256
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"

SYSTEM_PROMPT = (
    "You are an action planner. "
    "Given a user query, generate a step-by-step web search plan "
    "needed to answer the query.\n"
    "Format each step exactly as:\n"
    "Step N: <description>"
)

_STEP_RE = re.compile(r'Step\s+\d+:\s*(.+)', re.IGNORECASE)


# ──────────────────────────── plan parsing ──────────────────────────

def parse_planner_output(raw_output: str) -> list:
    """
    Extract step descriptions from raw planner text.
    Returns a list of strings like: ['Find the 2023 KBO regular season MVP', ...]
    """
    steps = [s.strip() for s in _STEP_RE.findall(raw_output)]
    return steps


# ─────────────────────────── planner class ──────────────────────────

class ActionPlanner:

    def __init__(
        self,
        mode: str = "base",
        adapter_path: Optional[str] = None,
        base_model: str = BASE_MODEL,
    ):
        """
        mode         : "base" or "finetuned"
        adapter_path : path to saved LoRA adapter (required when mode="finetuned")
        """
        assert mode in ("base", "finetuned"), "mode must be 'base' or 'finetuned'"
        if mode == "finetuned" and not adapter_path:
            raise ValueError("adapter_path is required when mode='finetuned'")

        self.mode = mode
        print(f"[Planner] Initialising — mode: {mode}, base: {base_model}")

        # load in 4-bit to save VRAM
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model, trust_remote_code=True
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token

        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )

        if mode == "finetuned":
            print(f"[Planner] Loading adapter: {adapter_path}")
            self.model = PeftModel.from_pretrained(base, adapter_path)
        else:
            self.model = base

        self.model.generation_config.temperature = None
        self.model.generation_config.top_p = None
        self.model.generation_config.top_k = None
        self.model.eval()
        print("[Planner] Ready.")

    def plan(self, query: str) -> list:
        """
        Generate an action plan for the given query.
        Returns a list of step description strings.
        """
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": f"Query: {query}"},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([prompt], return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated = outputs[0][inputs["input_ids"].shape[1]:]
        raw = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        steps = parse_planner_output(raw)
        return steps, raw   # also return raw for debugging


# ──────────────────────────────── CLI ───────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run ActionPlanner on a single query.")
    parser.add_argument("--query",   required=True)
    parser.add_argument("--mode",    default="base", choices=["base", "finetuned"])
    parser.add_argument("--adapter", default=None, help="Path to LoRA adapter")
    parser.add_argument("--base_model", default=BASE_MODEL)
    args = parser.parse_args()

    planner = ActionPlanner(
        mode=args.mode,
        adapter_path=args.adapter,
        base_model=args.base_model,
    )
    steps, raw = planner.plan(args.query)

    print("\n[Planner] Raw output:")
    print(raw)
    print("\n[Planner] Parsed plan:")
    for i, s in enumerate(steps, 1):
        print(f"  Step {i}: {s}")


if __name__ == "__main__":
    main()
