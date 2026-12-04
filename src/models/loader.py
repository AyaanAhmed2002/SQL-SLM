"""Model and Tokenizer Loader for Qwen2.5-Coder-1.5B-Instruct.

Supports:
- Auto-device placement (CUDA / CPU / MPS)
- 4-bit BitsAndBytes quantization on CUDA (Colab T4 / Kaggle)
- CPU fallback with float32 for local development
- LoRA adapter loading and merging
"""

from __future__ import annotations
import os
import torch
from pathlib import Path
from typing import Any, Dict, List, Optional
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel


class ModelLoader:
    """Manages loading base model, tokenizer, and LoRA adapters."""

    DEFAULT_MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

    @classmethod
    def get_device(cls, requested: str = "auto") -> str:
        """Resolve optimal execution device."""
        if requested != "auto":
            return requested
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @classmethod
    def load_tokenizer(cls, model_id_or_path: str = DEFAULT_MODEL_ID):
        """Load Hugging Face tokenizer with proper padding settings."""
        tokenizer = AutoTokenizer.from_pretrained(
            model_id_or_path,
            trust_remote_code=True,
            padding_side="right",
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    @classmethod
    def load_model(
        cls,
        model_id_or_path: str = DEFAULT_MODEL_ID,
        load_in_4bit: bool = True,
        adapter_path: Optional[str | Path] = None,
        device: str = "auto",
    ):
        """Load causal language model, optionally with 4-bit quantization and LoRA adapter."""
        target_device = cls.get_device(device)
        is_cuda = target_device == "cuda"

        quantization_config = None
        torch_dtype = torch.float32

        if is_cuda and load_in_4bit:
            # 4-bit QLoRA configuration for NVIDIA T4 GPU
            compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            device_map = "auto"
        elif is_cuda:
            torch_dtype = torch.float16
            device_map = "auto"
        else:
            # CPU execution
            device_map = "cpu"
            torch_dtype = torch.float32

        print(f"Loading {model_id_or_path} on {target_device} (4-bit: {is_cuda and load_in_4bit})...")

        model_kwargs: Dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "trust_remote_code": True,
        }
        if quantization_config:
            model_kwargs["quantization_config"] = quantization_config
            model_kwargs["device_map"] = device_map
        elif is_cuda:
            model_kwargs["device_map"] = device_map

        model = AutoModelForCausalLM.from_pretrained(
            model_id_or_path,
            **model_kwargs,
        )

        if not is_cuda:
            model = model.to(target_device)

        # Attach LoRA adapter if provided
        if adapter_path:
            adapter_str = str(adapter_path)
            if os.path.exists(adapter_str):
                print(f"Attaching LoRA adapter from {adapter_str}...")
                model = PeftModel.from_pretrained(model, adapter_str)
                model.eval()

        return model


class SQLGenerator:
    """Inference wrapper for generating SQL queries from chat prompts."""

    def __init__(
        self,
        model,
        tokenizer,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.device = next(model.parameters()).device

    def generate(self, messages: List[Dict[str, str]]) -> str:
        """Format messages with chat template and generate SQL."""
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            gen_kwargs = {
                "max_new_tokens": self.max_new_tokens,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
            }
            if self.temperature > 0.0:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = self.temperature
                gen_kwargs["top_p"] = 0.95
            else:
                gen_kwargs["do_sample"] = False  # Greedy decoding for deterministic code

            outputs = self.model.generate(**inputs, **gen_kwargs)

        # Slice generated response tokens (excluding prompt)
        input_len = inputs["input_ids"].shape[1]
        response_tokens = outputs[0][input_len:]
        decoded = self.tokenizer.decode(response_tokens, skip_special_tokens=True)

        return decoded.strip()
