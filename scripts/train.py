"""Stage 3 — LoRA fine-tune Qwen on the forecasting examples.

Tokenizes prompt/completion pairs with loss masking (prompt tokens -> -100,
only the completion + EOS are scored) and runs a LoRA fine-tuning stage.
Saves the adapter under outputs/adapter/.

Run:
    python scripts/train.py --epochs 3 --batch-size 16
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data import Dataset

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model

from pathlib import Path

from config import EXAMPLES_DIR, OUTPUT_DIR


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class ForecastDataset(Dataset):
    """Tokenizes on the fly with loss masking over the prompt."""

    def __init__(self, examples, tokenizer):
        self.examples = examples
        self.tok = tokenizer

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        # A trailing newline separates prompt from the completion, matching eval.
        p_ids = self.tok(ex["prompt"] + "\n", add_special_tokens=False)["input_ids"]
        c_ids = self.tok(ex["completion"], add_special_tokens=False)["input_ids"] + [
            self.tok.eos_token_id
        ]
        input_ids = p_ids + c_ids
        labels = [-100] * len(p_ids) + c_ids
        return {"input_ids": input_ids, "labels": labels}


@dataclass
class PadCollator:
    """Pads input_ids with pad_token_id and labels with -100."""

    pad_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            ids = f["input_ids"]
            lab = f["labels"]
            pad = max_len - len(ids)
            input_ids.append(ids + [self.pad_token_id] * pad)
            attention_mask.append([1] * len(ids) + [0] * pad)
            labels.append(lab + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-name",
        required=True,
        help="HuggingFace Hub ID or local path to the base model.",
    )
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR / "adapter"))
    parser.add_argument("--examples-dir", default=str(EXAMPLES_DIR))
    args = parser.parse_args()

    examples_dir = Path(args.examples_dir)
    train_examples = load_jsonl(examples_dir / "train.jsonl")
    val_examples = load_jsonl(examples_dir / "val.jsonl")
    print(f"train={len(train_examples)} val={len(val_examples)} examples")

    # --model-name is required: pass a local checkpoint path or a HuggingFace Hub ID, in which
    # case transformers downloads and caches it automatically on first use:
    #
    #   python scripts/train.py --model-name Qwen/Qwen2.5-0.5B-Instruct
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else (torch.float16 if cuda else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        torch_dtype=dtype,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    if getattr(model.config, "use_cache", None):
        model.config.use_cache = False  # required with gradient checkpointing / training

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = ForecastDataset(train_examples, tokenizer)
    val_ds = ForecastDataset(val_examples, tokenizer) if val_examples else None
    collator = PadCollator(pad_token_id=tokenizer.pad_token_id)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=25,
        save_strategy="epoch",
        eval_strategy="epoch" if val_ds is not None else "no",
        bf16=bf16,
        fp16=not bf16 and torch.cuda.is_available(),
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    trainer.train()

    trainer.save_model(args.output_dir)          # LoRA adapter
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved adapter + tokenizer to {args.output_dir}")


if __name__ == "__main__":
    main()
