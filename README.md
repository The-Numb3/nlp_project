# Agent Training with Action Planning

## Project Structure

```
Project1/
├── data/
│   ├── qa_data/
│   │   ├── train.json          # Dataset A — train (120+)
│   │   └── test.json           # Dataset A — test  (30+)
│   └── planning_data/
│       └── train.json          # Dataset B — fine-tuning only (train set queries only!)
│
├── utils/
│   └── validate_data.py        # Data validation script
│
├── planner.py                  # Action Planner (base / finetuned)
├── agent_executor.py           # Agent Executor (Tavily + Qwen)
├── train.py                    # QLoRA fine-tuning
├── eval.py                     # Evaluation pipeline
└── requirements.txt
```

---

## Data Format

### Dataset A — QA Data (`data/qa_data/`)
```json
[
  {
    "id": "qa_001",
    "query": "What team does the 2023 KBO MVP play for?",
    "answer": "NC Dinos"
  }
]
```
- `train.json` : 120 or more samples
- `test.json`  : 30 or more samples

### Dataset B — Action Planning Data (`data/planning_data/train.json`)
```json
[
  {
    "id": "plan_001",
    "query": "What team does the 2023 KBO MVP play for?",
    "plan": [
      "Find the 2023 KBO regular season MVP",
      "Find the team that the 2023 KBO regular season MVP plays for"
    ]
  }
]
```
> ⚠️ **Dataset B must only use queries from Dataset A train set.**
> Using queries from the test set will result in a score penalty.

---

## How to Run

### 0. Environment Setup

**Install Miniconda (if not installed)**
```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
source ~/.bashrc
```

**Create conda environment and install packages**
```bash
cd Project1
conda create -n project1 python=3.10 -y
conda activate project1
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 0-1. W&B Setup (optional)
```bash
wandb login          # one-time setup — enter API key at https://wandb.ai/authorize
```
Pass `--wandb_project` when running `train.py` to enable logging. Omit to disable.

### 1. Data Validation
```bash
python utils/validate_data.py \
    --qa_train data/qa_data/train.json \
    --qa_test  data/qa_data/test.json \
    --plan     data/planning_data/train.json
```

### 2. Evaluation
```bash
# Base model only
python eval.py \
    --qa_test    data/qa_data/test.json \
    --tavily_key YOUR_TAVILY_API_KEY \
    --output     results/eval_base.json

# Fine-tuned model only
python eval.py \
    --qa_test    data/qa_data/test.json \
    --adapter    checkpoints/planner \
    --tavily_key YOUR_TAVILY_API_KEY \
    --output     results/eval_finetuned.json
```

### 3. Fine-tuning
```bash
python train.py \
    --data           data/planning_data/train.json \
    --output         checkpoints/planner \
    --epochs         3 \
    --wandb_project  agent-training
```

### 4. (Optional) Single Query Test
```bash
# Planner test
python planner.py \
    --query "Compare 2023 KBO MVP and Korean Series MVP stats" \
    --mode  finetuned \
    --adapter checkpoints/planner

# Executor test
python agent_executor.py \
    --query "Who won the 2023 KBO MVP?" \
    --plan  'Find the 2023 KBO regular season MVP'
```

### 5. Automated Linux Pipeline

The pipeline validates the datasets, evaluates the base planner, and reads the
base task success rate from `results/eval_base.json`. If the rate is strictly
below `0.40`, it fine-tunes the planner and runs the fine-tuned evaluation.

```bash
export TAVILY_API_KEY="your-tavily-api-key"
chmod +x scripts/run_pipeline.sh
./scripts/run_pipeline.sh
```

API keys are read from environment variables and are not passed on the command
line. Optional settings can also be supplied as environment variables:

```bash
BASE_SUCCESS_THRESHOLD=0.40 EPOCHS=3 WANDB_PROJECT=agent-training \
    ./scripts/run_pipeline.sh
```

The main configurable variables are `PYTHON_BIN`, `QA_TRAIN`, `QA_TEST`,
`PLAN_DATA`, `BASE_MODEL`, `ADAPTER_OUTPUT`, `RESULTS_DIR`, `EPOCHS`,
`LEARNING_RATE`, `BATCH_SIZE`, and `GRAD_ACCUM`.

---

## Evaluation Metric
| Metric | Description |
|---|---|
| Task success rate | Whether the agent's final answer contains the reference answer (baseline vs fine-tuned) |

---
