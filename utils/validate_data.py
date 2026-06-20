"""
validate_data.py

Validates student-submitted datasets (Dataset A and Dataset B).
Checks format, required fields, minimum counts, and data leakage.

Usage:
    python validate_data.py --qa_train data/qa_data/train.json \
                            --qa_test  data/qa_data/test.json \
                            --plan     data/planning_data/train.json
"""

import json
import argparse
import sys
from pathlib import Path


# ───────────────────────────── helpers ──────────────────────────────

def load_json(path: str) -> list:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array in {path}, got {type(data)}")
    return data


def extract_queries(dataset: list) -> set:
    return {item.get("query", "").strip() for item in dataset}


def validate_plan_steps(plan: list, item_id: str) -> list[str]:
    """Return list of error strings for a single plan."""
    errors = []
    if not isinstance(plan, list) or len(plan) == 0:
        errors.append(f"[{item_id}] 'plan' must be a non-empty list.")
        return errors
    for i, step in enumerate(plan):
        if not isinstance(step, str):
            errors.append(f"[{item_id}] Step {i+1} must be a string.")
        elif not step.strip():
            errors.append(f"[{item_id}] Step {i+1} must not be empty.")
    return errors


# ──────────────────────── per-dataset validators ────────────────────

def validate_qa(data: list, split_name: str, min_count: int) -> tuple[int, int]:
    """
    Validate QA dataset.
    Returns (error_count, warning_count).
    """
    errors, warnings = 0, 0
    seen_ids, seen_queries = set(), set()

    print(f"\n{'='*55}")
    print(f"  Validating Dataset A — QA ({split_name})")
    print(f"{'='*55}")
    print(f"  Total samples : {len(data)}")

    # minimum count
    if len(data) < min_count:
        print(f"  [FAIL] Not enough samples: {len(data)} < {min_count} required.")
        errors += 1
    else:
        print(f"  [OK]    Sample count meets minimum ({min_count}).")

    for item in data:
        item_id = item.get("id", "<no id>")

        # required fields
        for field in ("id", "query", "answer"):
            if field not in item:
                print(f"  [FAIL] [{item_id}] Missing required field: '{field}'")
                errors += 1

        # duplicate ids
        if item_id in seen_ids:
            print(f"  [FAIL] Duplicate id: {item_id}")
            errors += 1
        seen_ids.add(item_id)

        # duplicate queries
        q = item.get("query", "").strip()
        if q in seen_queries:
            print(f"  [WARN]  Duplicate query: \"{q[:60]}\"")
            warnings += 1
        seen_queries.add(q)

        # empty values
        if not q:
            print(f"  [FAIL] [{item_id}] 'query' is empty.")
            errors += 1
        if not str(item.get("answer", "")).strip():
            print(f"  [FAIL] [{item_id}] 'answer' is empty.")
            errors += 1

    if errors == 0:
        print(f"  [OK]    All fields and formats look good.")
    print(f"  Result  : {errors} failed, {warnings} warning(s)")
    return errors, warnings


def validate_planning(data: list, qa_test_queries: set) -> tuple[int, int]:
    """
    Validate Dataset B (Action Planning).
    Also checks for test-set leakage.
    Returns (error_count, warning_count).
    """
    errors, warnings = 0, 0
    seen_ids, seen_queries = set(), set()

    print(f"\n{'='*55}")
    print(f"  Validating Dataset B — Action Planning")
    print(f"{'='*55}")
    print(f"  Total samples : {len(data)}")

    for item in data:
        item_id = item.get("id", "<no id>")

        # required fields
        for field in ("id", "query", "plan"):
            if field not in item:
                print(f"  [FAIL] [{item_id}] Missing required field: '{field}'")
                errors += 1

        # duplicate ids
        if item_id in seen_ids:
            print(f"  [FAIL] Duplicate id: {item_id}")
            errors += 1
        seen_ids.add(item_id)

        # duplicate queries
        q = item.get("query", "").strip()
        if q in seen_queries:
            print(f"  [WARN]  Duplicate query: \"{q[:60]}\"")
            warnings += 1
        seen_queries.add(q)

        # empty query
        if not q:
            print(f"  [FAIL] [{item_id}] 'query' is empty.")
            errors += 1

        # plan format
        plan = item.get("plan", [])
        step_errors = validate_plan_steps(plan, item_id)
        for e in step_errors:
            print(f"  [FAIL] {e}")
        errors += len(step_errors)

        # ── test leakage check ──────────────────────────────────────
        if q in qa_test_queries:
            print(
                f"  [FAIL] [{item_id}] DATA LEAKAGE DETECTED!\n"
                f"          Query also appears in QA test set:\n"
                f"          \"{q[:80]}\""
            )
            errors += 1

    if errors == 0:
        print(f"  [OK]    All fields, formats, and leakage checks passed.")
    print(f"  Result  : {errors} failed, {warnings} warning(s)")
    return errors, warnings


# ──────────────────────────────── main ──────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Validate agent training datasets (Dataset A & B)."
    )
    parser.add_argument("--qa_train", required=True, help="Path to QA train JSON")
    parser.add_argument("--qa_test",  required=True, help="Path to QA test JSON")
    parser.add_argument("--plan",     required=True, help="Path to planning train JSON")
    parser.add_argument("--qa_train_min", type=int, default=120,
                        help="Minimum samples for QA train (default: 120)")
    parser.add_argument("--qa_test_min",  type=int, default=30,
                        help="Minimum samples for QA test  (default: 30)")
    args = parser.parse_args()

    total_errors, total_warnings = 0, 0

    # ── Load ──────────────────────────────────────────────────────
    try:
        qa_train_data  = load_json(args.qa_train)
        qa_test_data   = load_json(args.qa_test)
        planning_data  = load_json(args.plan)
    except (FileNotFoundError, ValueError) as e:
        print(f"\n[FATAL] {e}")
        sys.exit(1)

    # ── Validate Dataset A ───────────────────────────────────────
    e, w = validate_qa(qa_train_data, "train", args.qa_train_min)
    total_errors += e; total_warnings += w

    e, w = validate_qa(qa_test_data, "test", args.qa_test_min)
    total_errors += e; total_warnings += w

    # ── Validate Dataset B (with leakage check) ──────────────────
    qa_test_queries = extract_queries(qa_test_data)
    e, w = validate_planning(planning_data, qa_test_queries)
    total_errors += e; total_warnings += w

    # ── Summary ──────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"  SUMMARY")
    print(f"{'='*55}")
    print(f"  QA train samples    : {len(qa_train_data)}")
    print(f"  QA test  samples    : {len(qa_test_data)}")
    print(f"  Planning samples    : {len(planning_data)}")
    print(f"  Total failed        : {total_errors}")
    print(f"  Total warnings      : {total_warnings}")

    if total_errors == 0:
        print("\n  ✅  All checks passed! Dataset is ready for submission.")
        sys.exit(0)
    else:
        print(f"\n  ❌  {total_errors} check(s) failed. Please fix before submitting.")
        sys.exit(1)


if __name__ == "__main__":
    main()
