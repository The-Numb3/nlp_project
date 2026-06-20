#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
QA_TRAIN="${QA_TRAIN:-data/qa_data/train.json}"
QA_TEST="${QA_TEST:-data/qa_data/test.json}"
PLAN_DATA="${PLAN_DATA:-data/planning_data/train.json}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
ADAPTER_OUTPUT="${ADAPTER_OUTPUT:-checkpoints/planner}"
RESULTS_DIR="${RESULTS_DIR:-results}"
BASE_SUCCESS_THRESHOLD="${BASE_SUCCESS_THRESHOLD:-0.40}"
EPOCHS="${EPOCHS:-3}"
LEARNING_RATE="${LEARNING_RATE:-2e-4}"
BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"

BASE_RESULT="${RESULTS_DIR}/eval_base.json"
FINETUNED_RESULT="${RESULTS_DIR}/eval_finetuned.json"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    echo "[Pipeline] Python executable not found: ${PYTHON_BIN}" >&2
    exit 1
fi

mkdir -p "${RESULTS_DIR}"

echo "[Pipeline] 1/4 Validating datasets"
"${PYTHON_BIN}" utils/validate_data.py \
    --qa_train "${QA_TRAIN}" \
    --qa_test "${QA_TEST}" \
    --plan "${PLAN_DATA}"

if [[ -z "${TAVILY_API_KEY:-}" ]]; then
    echo "[Pipeline] TAVILY_API_KEY must be set for evaluation." >&2
    exit 1
fi

echo "[Pipeline] 2/4 Evaluating the base planner"
"${PYTHON_BIN}" eval.py \
    --qa_test "${QA_TEST}" \
    --base_model "${BASE_MODEL}" \
    --output "${BASE_RESULT}"

BASE_RATE="$("${PYTHON_BIN}" - "${BASE_RESULT}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as result_file:
    result = json.load(result_file)

try:
    rate = float(result["baseline"]["task_success_rate"])
except (KeyError, TypeError, ValueError) as exc:
    raise SystemExit(f"Invalid base evaluation result: {exc}")

print(rate)
PY
)"

echo "[Pipeline] Base task success rate: ${BASE_RATE} (threshold: ${BASE_SUCCESS_THRESHOLD})"

if "${PYTHON_BIN}" - "${BASE_RATE}" "${BASE_SUCCESS_THRESHOLD}" <<'PY'
import sys

try:
    rate = float(sys.argv[1])
    threshold = float(sys.argv[2])
except ValueError as exc:
    raise SystemExit(f"Success rate and threshold must be numeric: {exc}")

if not 0.0 <= threshold <= 1.0:
    raise SystemExit("BASE_SUCCESS_THRESHOLD must be between 0.0 and 1.0")

raise SystemExit(0 if rate < threshold else 1)
PY
then
    echo "[Pipeline] 3/4 Base rate is below the threshold; fine-tuning the planner"

    TRAIN_ARGS=(
        --data "${PLAN_DATA}"
        --output "${ADAPTER_OUTPUT}"
        --base_model "${BASE_MODEL}"
        --epochs "${EPOCHS}"
        --lr "${LEARNING_RATE}"
        --batch_size "${BATCH_SIZE}"
        --grad_accum "${GRAD_ACCUM}"
    )
    if [[ -n "${WANDB_PROJECT:-}" ]]; then
        TRAIN_ARGS+=(--wandb_project "${WANDB_PROJECT}")
    fi

    "${PYTHON_BIN}" train.py "${TRAIN_ARGS[@]}"

    echo "[Pipeline] 4/4 Evaluating the fine-tuned planner"
    "${PYTHON_BIN}" eval.py \
        --qa_test "${QA_TEST}" \
        --adapter "${ADAPTER_OUTPUT}" \
        --base_model "${BASE_MODEL}" \
        --output "${FINETUNED_RESULT}"

    echo "[Pipeline] Completed. Results: ${BASE_RESULT}, ${FINETUNED_RESULT}"
else
    echo "[Pipeline] Base rate is at least ${BASE_SUCCESS_THRESHOLD}; skipping fine-tuning and fine-tuned evaluation."
    echo "[Pipeline] Completed. Result: ${BASE_RESULT}"
fi
