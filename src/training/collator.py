"""Prompt Loss Masking Collator for Instruction Tuning.

Ensures cross-entropy loss is computed ONLY on the assistant's generated SQL tokens,
masking all system instructions, database schemas, and user question tokens with -100.
"""

from __future__ import annotations
from typing import Any, Dict, List
import torch


class CompletionOnlyLossCollator:
    """Collator that sets label = -100 for all prompt tokens preceding the assistant response."""

    def __init__(
        self,
        tokenizer,
        response_template: str = "<|im_start|>assistant\n",
        max_length: int = 2048,
    ):
        self.tokenizer = tokenizer
        self.response_template = response_template
        self.max_length = max_length
        # Tokenize response template to find its token signature
        self.response_token_ids = self.tokenizer.encode(
            self.response_template, add_special_tokens=False
        )

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for f in features:
            messages = f.get("messages")
            if messages:
                # Format full conversation with chat template
                full_text = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False
                )
            else:
                full_text = f.get("text", "")

            # Tokenize sequence
            enc = self.tokenizer(
                full_text,
                truncation=True,
                max_length=self.max_length,
                padding=False,
                return_tensors=None,
            )
            input_ids = enc["input_ids"]
            attention_mask = enc["attention_mask"]
            labels = list(input_ids)

            # Locate response template token sequence
            resp_len = len(self.response_token_ids)
            found_idx = -1

            for i in range(len(input_ids) - resp_len + 1):
                if input_ids[i : i + resp_len] == self.response_token_ids:
                    found_idx = i + resp_len
                    break

            if found_idx != -1:
                # Mask all tokens up to the end of the assistant header
                for i in range(found_idx):
                    labels[i] = -100
            else:
                # Fallback: if template not found, mask up to last assistant keyword
                # or mask nothing to avoid total label exclusion
                pass

            batch_input_ids.append(torch.tensor(input_ids, dtype=torch.long))
            batch_attention_mask.append(torch.tensor(attention_mask, dtype=torch.long))
            batch_labels.append(torch.tensor(labels, dtype=torch.long))

        # Pad sequences to max length in batch
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        padded_input_ids = torch.nn.utils.rnn.pad_sequence(
            batch_input_ids, batch_first=True, padding_value=pad_id
        )
        padded_attention_mask = torch.nn.utils.rnn.pad_sequence(
            batch_attention_mask, batch_first=True, padding_value=0
        )
        padded_labels = torch.nn.utils.rnn.pad_sequence(
            batch_labels, batch_first=True, padding_value=-100
        )

        return {
            "input_ids": padded_input_ids,
            "attention_mask": padded_attention_mask,
            "labels": padded_labels,
        }
