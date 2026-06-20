"""
train.py

Fine-tunes Qwen2.5-3B on action planning data (Dataset B)
using QLoRA (4-bit quantisation + LoRA adapters).

Requirements  : transformers, peft, bitsandbytes, datasets, trl, torch
GPU           : 20 GB VRAM is sufficient with the default settings below.

Usage:
    python train.py \
        --data  data/planning_data/train.json \
        --output checkpoints/planner \
        [--epochs 3] [--lr 2e-4] [--batch_size 4]
"""

import json
import argparse
import os
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig


# ─────────────────────────── configuration ──────────────────────────

BASE_MODEL   = "Qwen/Qwen2.5-3B-Instruct"
MAX_SEQ_LEN  = 1024      # keep short to fit 20 GB


# ──────────────────────── prompt formatting ─────────────────────────

SYSTEM_PROMPT = (
    "You are an action planner. "
    "Given a user query, generate a step-by-step web search plan "
    "needed to answer the query.\n"
    "Format each step exactly as:\n"
    "Step N: <description>"
)


def format_sample(item: dict) -> str:
    """
    Convert one Dataset-B sample into a Qwen chat-template string.

    Input  : {"query": "...", "plan": ["Find ...", ...]}
    Output : full prompt+completion string for SFT
    """
    query = item["query"]
    plan_steps = item["plan"]

    # Build the ground-truth completion
    plan_text = "\n".join(
        f"Step {i}: {step}" for i, step in enumerate(plan_steps, 1)
    )

    messages = [
        {"role": "system",    "content": SYSTEM_PROMPT},
        {"role": "user",      "content": f"Query: {query}"},
        {"role": "assistant", "content": plan_text},
    ]
    return messages


# ──────────────────────────── data loading ──────────────────────────

def load_planning_data(path: str) -> Dataset:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)

    records = []
    for item in raw:
        messages = format_sample(item)
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        records.append({"text": text})

    return Dataset.from_list(records)


# ─────────────────────────── model loading ──────────────────────────

def load_model_and_tokenizer(base_model: str):
    # 4-bit quantisation config (QLoRA)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)

    # LoRA adapters
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                         "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


# ─────────────────────────────── main ───────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Fine-tune Action Planner (QLoRA)")
    parser.add_argument("--data",       required=True, help="Dataset B JSON path")
    parser.add_argument("--output",     default="checkpoints/planner",
                        help="Directory to save the fine-tuned adapter")
    parser.add_argument("--base_model", default=BASE_MODEL)
    parser.add_argument("--epochs",     type=int,   default=3)
    parser.add_argument("--lr",         type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int,   default=4,
                        help="Per-device train batch size")
    parser.add_argument("--grad_accum", type=int,   default=4,
                        help="Gradient accumulation steps "
                             "(effective batch = batch_size * grad_accum)")
    parser.add_argument("--wandb_project", default=None,
                        help="W&B project name (omit to disable W&B logging)")
    args = parser.parse_args()

    if args.wandb_project:
        os.environ["WANDB_PROJECT"] = args.wandb_project
    else:
        os.environ["WANDB_DISABLED"] = "true"

    print(f"[Train] Loading data from : {args.data}")
    dataset = load_planning_data(args.data)
    print(f"[Train] Samples           : {len(dataset)}")

    print(f"[Train] Loading model     : {args.base_model}")
    model, tokenizer = load_model_and_tokenizer(args.base_model)

    # NOTE: trl >= 0.13 merges SFT-specific options (dataset_text_field,
    # max_length, packing) into SFTConfig, and SFTTrainer takes
    # `processing_class` instead of the old `tokenizer` argument.
    training_args = SFTConfig(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        logging_steps=1,
        save_strategy="epoch",
        save_total_limit=2,
        report_to="wandb" if args.wandb_project else "none",
        optim="paged_adamw_8bit",   # memory-efficient optimiser
        # ── SFT-specific ──
        dataset_text_field="text",
        max_length=MAX_SEQ_LEN,
        packing=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    print("[Train] Starting fine-tuning...")
    trainer.train()

    print(f"[Train] Saving adapter to : {args.output}")
    trainer.model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print("[Train] Done.")


if __name__ == "__main__":
    main()
