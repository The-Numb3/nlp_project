"""
eval.py

Evaluation pipeline for the Agent Training project.
Compares two systems on Dataset A (test split):

  Baseline  : Qwen2.5-3B (base) planner  + Qwen2.5-3B executor
  Proposed  : Fine-tuned Qwen2.5-3B planner + Qwen2.5-3B executor

Metric:
  - Task success rate : does the agent's final answer contain the reference answer?

Memory-safe execution order:
  1. Base planner    → generate all plans → unload
  2. Fine-tuned planner → generate all plans → unload  (if --adapter given)
  3. Executor        → run all plans, score results → unload

Usage:
    python eval.py \
        --qa_test      data/qa_data/test.json \
        --adapter      checkpoints/planner \
        --tavily_key   YOUR_TAVILY_KEY \
        --output       results/eval_results.json
"""

import gc
import json
import argparse
import string
from pathlib import Path

import torch

from planner        import ActionPlanner
from agent_executor import AgentExecutor


# ──────────────────────────── answer check ──────────────────────────

def normalize(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())


def answer_is_correct(prediction: str, reference: str) -> bool:
    return normalize(reference) in normalize(prediction)


def free_vram(obj):
    del obj
    gc.collect()
    torch.cuda.empty_cache()


# ─────────────────────── phase 1: planning ──────────────────────────

def run_planner(planner: ActionPlanner, qa_test: list, system_name: str) -> list:
    """Generate plans for all test samples. Returns list of plan records."""
    print(f"\n{'='*60}")
    print(f"  Planning: {system_name}  ({len(qa_test)} samples)")
    print(f"{'='*60}")

    records = []
    for idx, sample in enumerate(qa_test, 1):
        pred_steps, raw_plan = planner.plan(sample["query"])
        records.append({
            "id":        sample.get("id", str(idx)),
            "query":     sample["query"],
            "reference": sample["answer"],
            "pred_plan": pred_steps,
            "raw_plan":  raw_plan,
        })
        print(f"  [{idx:3d}/{len(qa_test)}]  {sample['query'][:60]}")

    return records


# ─────────────────────── phase 2: execution ─────────────────────────

def run_executor(executor: AgentExecutor, plan_records: list, system_name: str) -> dict:
    """Execute plans and score results."""
    print(f"\n{'='*60}")
    print(f"  Executing: {system_name}  ({len(plan_records)} samples)")
    print(f"{'='*60}")

    results = []
    correct = 0
    n = len(plan_records)

    for idx, rec in enumerate(plan_records, 1):
        exec_result  = executor.run(query=rec["query"], plan=rec["pred_plan"])
        final_answer = exec_result["final_answer"]
        success      = answer_is_correct(final_answer, rec["reference"])
        if success:
            correct += 1

        results.append({
            "id":             rec["id"],
            "query":          rec["query"],
            "reference":      rec["reference"],
            "pred_plan":      rec["pred_plan"],
            "raw_plan":       rec["raw_plan"],
            "search_results": exec_result["search_results"],
            "final_answer":   final_answer,
            "success":        success,
        })

        status = "✓" if success else "✗"
        print(f"  [{idx:3d}/{n}] {status}  {rec['query'][:60]}")

    task_success_rate = correct / n if n else 0.0
    print(f"\n  Task success rate : {task_success_rate:.4f}  ({correct}/{n})")

    return {
        "system":            system_name,
        "n_samples":         n,
        "task_success_rate": round(task_success_rate, 4),
        "per_sample":        results,
    }


# ──────────────────────────────── main ──────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate baseline vs fine-tuned planner.")
    parser.add_argument("--qa_test",    required=True,  help="Dataset A test split JSON")
    parser.add_argument("--adapter",    default=None,   help="Path to fine-tuned LoRA adapter (omit to run baseline only)")
    parser.add_argument("--base_model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--tavily_key", default=None,   help="Tavily API key")
    parser.add_argument("--output",     default="results/eval_results.json")
    args = parser.parse_args()

    with open(args.qa_test, "r", encoding="utf-8") as f:
        qa_test = json.load(f)

    # ── phase 1: planning ────────────────────────────────────────
    if args.adapter:
        system_name = "Proposed (Fine-tuned planner)"
        result_key  = "proposed"
        planner     = ActionPlanner(mode="finetuned", adapter_path=args.adapter, base_model=args.base_model)
    else:
        system_name = "Baseline (Qwen2.5-3B base planner)"
        result_key  = "baseline"
        planner     = ActionPlanner(mode="base", base_model=args.base_model)
    plans = run_planner(planner, qa_test, system_name)
    free_vram(planner)
    print("[Memory] Planner unloaded.")

    # ── phase 2: executor ────────────────────────────────────────
    executor    = AgentExecutor(tavily_api_key=args.tavily_key, model_name=args.base_model, verbose=False)
    all_results = {}
    all_results[result_key] = run_executor(executor, plans, system_name)
    free_vram(executor)

    # ── save ─────────────────────────────────────────────────────
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n  Full results saved to: {args.output}")


if __name__ == "__main__":
    main()
