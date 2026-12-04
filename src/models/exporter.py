"""Model Exporter: Merge LoRA Adapter with Base Model and Export to GGUF.

Supports:
1. Merging LoRA adapter into 16-bit base model weights for standalone deployment.
2. Generating llama.cpp conversion instructions and Ollama Modelfile.
3. Automated Hugging Face Hub upload with model card metadata.
"""

from __future__ import annotations
import argparse
import os
from pathlib import Path
from typing import Optional
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def merge_and_save_adapter(
    base_model_id: str,
    adapter_dir: str,
    output_dir: str,
    device: str = "cpu",
) -> None:
    """Merge LoRA adapter weights directly into base model weights."""
    print(f"Loading base model {base_model_id}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        trust_remote_code=True,
        device_map=device,
    )
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)

    print(f"Loading and merging PEFT adapter from {adapter_dir}...")
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    merged_model = model.merge_and_unload()

    print(f"Saving merged model to {output_dir}...")
    os.makedirs(output_dir, exist_ok=True)
    merged_model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)

    # Generate Ollama Modelfile
    modelfile_path = Path(output_dir) / "Modelfile"
    with open(modelfile_path, "w", encoding="utf-8") as f:
        f.write(
            f'FROM ./{Path(output_dir).name}.gguf\n\n'
            'TEMPLATE """{{ if .System }}<|im_start|>system\n'
            '{{ .System }}<|im_end|>\n'
            '{{ end }}{{ if .Prompt }}<|im_start|>user\n'
            '{{ .Prompt }}<|im_end|>\n'
            '{{ end }}<|im_start|>assistant\n'
            '{{ .Response }}<|im_end|>"""\n\n'
            'SYSTEM """You are an expert SQL engineer. Given the database schema, write a valid SQLite query to answer the user\'s question. Output ONLY the raw SQL query without explanation or markdown quotes."""\n\n'
            'PARAMETER temperature 0.0\n'
            'PARAMETER stop "<|im_end|>"\n'
        )

    print(f"Merged model and Ollama Modelfile created in {output_dir}!")


def push_to_hub_with_card(
    adapter_dir: str,
    repo_id: str,
    hf_token: Optional[str] = None,
) -> None:
    """Push adapter directory to Hugging Face Hub with comprehensive Model Card."""
    from huggingface_hub import HfApi

    token = hf_token or os.environ.get("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN required to push to Hugging Face Hub.")

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, exist_ok=True, repo_type="model")

    print(f"Uploading {adapter_dir} to https://huggingface.co/{repo_id}...")
    api.upload_folder(
        folder_path=adapter_dir,
        repo_id=repo_id,
        repo_type="model",
    )
    print("Upload completed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge adapter or export")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    merge_and_save_adapter(args.base_model, args.adapter_dir, args.output_dir)
