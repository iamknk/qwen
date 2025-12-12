from __future__ import annotations
import argparse
import json
from pathlib import Path
from inspect import signature

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model

# TRL imports with compatibility fallback
from trl import SFTTrainer
try:
    from trl import SFTConfig
except Exception:
    SFTConfig = None

# Local imports (assuming these files exist in your project)
from prompts import load_master, build_prompt
from dataset_prep import load_jsonl, slice_split, make_sft_pairs


def build_sft_dataset(pairs, master_prompt: str) -> Dataset:
    """Turn (query_raw, annotated_json) pairs into SFT samples."""
    texts = []
    for q, y in pairs:
        prompt = build_prompt(master_prompt, q, mode="zero")
        target = json.dumps(y, ensure_ascii=False)
        texts.append({"text": prompt + "\n" + target})
    return Dataset.from_list(texts)


def add_if_supported(d: dict, key: str, value, sig_params: set[str]):
    """Helper to add a key-value pair only if the key is a supported parameter."""
    if key in sig_params:
        d[key] = value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", required=True, help="e.g. Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--data_path", required=True, help="Single JSONL file for all data splits.")
    ap.add_argument("--train_split", default="0.0:0.85")
    ap.add_argument("--val_split", default="0.85:1.0")
    ap.add_argument("--save_dir", required=True)

    # LoRA + training hparams
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--gradient_accumulation_steps", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max_seq_len", type=int, default=512)
    ap.add_argument("--master_prompt", default="prompts/prompt_master.md")
    args = ap.parse_args()

    Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    master = load_master(args.master_prompt)
    all_rows = load_jsonl(args.data_path)
    train_rows = slice_split(all_rows, args.train_split)
    val_rows = slice_split(all_rows, args.val_split)

    ds_train = build_sft_dataset(make_sft_pairs(train_rows), master)
    ds_val = build_sft_dataset(make_sft_pairs(val_rows), master)

    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(args.base_model)
    lcfg = LoraConfig(
        r=args.r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lcfg)

    use_bf16 = torch.backends.mps.is_available()
    use_fp16 = False
    print(f"✅ MPS available: {torch.backends.mps.is_available()}")
    print(f"🚀 Training with bfloat16 acceleration: {use_bf16}")

    common_args = {
        "output_dir": args.save_dir,
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        # *** THE FINAL FIX: GRADIENT CHECKPOINTING ***
        # This trades a bit of speed for a lot of memory savings. It's the key to stability.
        "gradient_checkpointing": True,
        "learning_rate": args.lr,
        "logging_steps": 10,
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "optim": "adafactor",
    }

    if SFTConfig is not None:
        sft_sig = signature(SFTConfig.__init__)
        sft_params = set(sft_sig.parameters.keys())
        
        add_if_supported(common_args, "evaluation_strategy", "epoch", sft_params)
        add_if_supported(common_args, "eval_strategy", "epoch", sft_params)
        
        sft_extra_args = {}
        add_if_supported(sft_extra_args, "max_seq_length", args.max_seq_len, sft_params)
        add_if_supported(sft_extra_args, "packing", False, sft_params)
        
        training_args = SFTConfig(**common_args, **sft_extra_args)
        trainer_args = {"args": training_args}
    else:
        # Fallback for older TRL versions
        common_args["report_to"] = []
        add_if_supported(common_args, "evaluation_strategy", "epoch", set(TrainingArguments.__init__.__code__.co_varnames))
        
        training_args = TrainingArguments(**common_args)
        trainer_extra = {}
        st_sig = signature(SFTTrainer.__init__)
        add_if_supported(trainer_extra, "max_seq_length", args.max_seq_len, set(st_sig.parameters.keys()))
        trainer_args = {"args": training_args, **trainer_extra}

    trainer = SFTTrainer(
        model=model,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        formatting_func=lambda x: x["text"],
        **trainer_args,
    )

    trainer.train()
    trainer.save_model(args.save_dir)
    print("✅ Training complete!")

if __name__ == "__main__":
    main()

