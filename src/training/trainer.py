"""End-to-End QLoRA Training Pipeline for SQL-SLM.

Designed to execute on free-tier Google Colab (1x NVIDIA T4, 16 GB VRAM)
or Kaggle GPU environments. Supports controlled ablation studies:
- Exp 1: LoRA Rank (r=16 vs r=32)
- Exp 2: Learning Rate (2e-4 vs 1e-4)
- Exp 3: Schema Representation (Format A DDL+Samples vs Format B Compact)
- Exp 4: Training Sample Size (500, 1000, 3000, Full)
"""

from __future__ import annotations
import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from src.training.collator import CompletionOnlyLossCollator


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl_dataset(file_path: str | Path, limit: int = -1) -> List[Dict[str, Any]]:
    """Load JSONL dataset with optional sample size limit."""
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    if limit > 0 and limit < len(data):
        random.seed(42)
        data = random.sample(data, limit)
    return data


def run_qlora_training(
    train_data_path: str = "data/processed/train_format_a.jsonl",
    dev_data_path: str = "data/processed/dev_format_a.jsonl",
    output_dir: str = "checkpoints/sql_slm_qwen1.5b",
    model_id: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    learning_rate: float = 2e-4,
    num_train_epochs: int = 3,
    per_device_train_batch_size: int = 2,
    gradient_accumulation_steps: int = 8,
    sample_size: int = -1,
    report_to: str = "none",
    resume_from_checkpoint: Optional[str] = None,
) -> None:
    """Execute QLoRA fine-tuning run with bitsandbytes 4-bit quantization."""
    set_seed(42)
    os.makedirs(output_dir, exist_ok=True)

    print("==================================================")
    print("           SQL-SLM QLoRA TRAINING RUN             ")
    print("==================================================")
    print(f"Base Model:       {model_id}")
    print(f"LoRA Rank (r):    {lora_r} | Alpha: {lora_alpha}")
    print(f"Learning Rate:    {learning_rate}")
    print(f"Sample Limit:     {sample_size if sample_size > 0 else 'Full Dataset'}")
    print(f"Batch Size (eff): {per_device_train_batch_size * gradient_accumulation_steps}")
    print(f"Output Directory: {output_dir}")
    print("==================================================")

    # 1. Load Datasets
    raw_train = load_jsonl_dataset(train_data_path, limit=sample_size)
    raw_dev = load_jsonl_dataset(dev_data_path, limit=200)  # fast eval split

    train_dataset = Dataset.from_list(raw_train)
    eval_dataset = Dataset.from_list(raw_dev)
    print(f"Train samples: {len(train_dataset)} | Dev samples: {len(eval_dataset)}")

    # 2. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, trust_remote_code=True, padding_side="right"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 3. 4-bit Quantization Configuration
    is_cuda = torch.cuda.is_available()
    compute_dtype = torch.bfloat16 if is_cuda and torch.cuda.is_bf16_supported() else torch.float16

    bnb_config = None
    if is_cuda:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    model_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": compute_dtype if is_cuda else torch.float32,
    }
    if bnb_config:
        model_kwargs["quantization_config"] = bnb_config
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["device_map"] = "cpu"

    print("Loading base model...")
    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)

    if is_cuda:
        model = prepare_model_for_kbit_training(model)

    # 4. LoRA Adapter Configuration
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 5. Data Collator with Completion-Only Loss Masking
    collator = CompletionOnlyLossCollator(
        tokenizer=tokenizer,
        response_template="<|im_start|>assistant\n",
        max_length=2048,
    )

    # 6. Training Arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_steps=25,
        evaluation_strategy="steps",
        eval_steps=250,
        save_strategy="steps",
        save_steps=250,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to=[report_to] if report_to != "none" else [],
        fp16=(is_cuda and compute_dtype == torch.float16),
        bf16=(is_cuda and compute_dtype == torch.bfloat16),
        optim="paged_adamw_8bit" if is_cuda else "adamw_torch",
        gradient_checkpointing=True if is_cuda else False,
    )

    # 7. SFT Trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        max_seq_length=2048,
    )

    print("Starting training loop...")
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    # 8. Save Final Best Adapter & Tokenizer
    best_adapter_dir = os.path.join(output_dir, "best_adapter")
    trainer.model.save_pretrained(best_adapter_dir)
    tokenizer.save_pretrained(best_adapter_dir)

    print(f"\nTraining completed! Adapter saved -> {best_adapter_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SQL-SLM QLoRA Training")
    parser.add_argument("--train_data", type=str, default="data/processed/train_format_a.jsonl")
    parser.add_argument("--dev_data", type=str, default="data/processed/dev_format_a.jsonl")
    parser.add_argument("--output_dir", type=str, default="checkpoints/sql_slm_qwen1.5b")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--sample_size", type=int, default=-1)
    parser.add_argument("--report_to", type=str, default="none")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    run_qlora_training(
        train_data_path=args.train_data,
        dev_data_path=args.dev_data,
        output_dir=args.output_dir,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        sample_size=args.sample_size,
        report_to=args.report_to,
        resume_from_checkpoint=args.resume,
    )
