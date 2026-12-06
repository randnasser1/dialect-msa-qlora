"""QLoRA fine-tuning for dialect->MSA translation, sized for one Kaggle T4 (16 GB).

    python -m dialect_msa.train_qlora --config configs/qwen2.5-1.5b.yaml
    python -m dialect_msa.train_qlora --config configs/qwen2.5-1.5b.yaml --set max_steps=30   # timing run
    python -m dialect_msa.train_qlora --config configs/qwen2.5-1.5b.yaml --resume             # continue

T4 constraints this script follows: no bf16 (fp16 compute and fp16 mixed
precision instead), no FlashAttention 2 (PyTorch SDPA instead), and a single
GPU (Kaggle's second T4 is hidden, because 4-bit models and DataParallel do not
mix). Loss is computed on the MSA answer only, using the same zero-shot prompt
as the prompting baselines.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import argparse
import inspect
import json
import math
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import yaml

from .prompts import encode_for_training


def load_config(path: str, overrides: list[str]) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, value = item.split("=", 1)
        if key not in cfg:
            raise KeyError(f"unknown config key {key!r}")
        cfg[key] = yaml.safe_load(value)
    return cfg


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def select(records: list[dict], cfg: dict, cap: int, seed: int) -> list[dict]:
    corpora, dialects = set(cfg["corpora"] or []), set(cfg["dialects"] or [])
    groups = defaultdict(list)
    for r in records:
        if (not corpora or r["corpus"] in corpora) and (not dialects or r["dialect"] in dialects):
            groups[(r["corpus"], r["dialect"])].append(r)
    picked = []
    for key in sorted(groups):
        items = sorted(groups[key], key=lambda r: r["id"])
        random.Random(f"{seed}-{key}").shuffle(items)
        picked += items[:cap] if cap and cap > 0 else items
    random.Random(seed).shuffle(picked)
    return picked


def encode_all(tok, records, cfg) -> tuple[list[dict], int]:
    examples, too_long = [], 0
    for r in records:
        dialect = r["dialect"] if cfg["dialect_in_prompt"] else None
        for ref in r["refs"][:1] if r["split"] != "train" else r["refs"]:
            ex = encode_for_training(tok, r["src"], ref, dialect, cfg["chat_template_kwargs"])
            if len(ex["input_ids"]) > cfg["max_seq_len"]:
                too_long += 1  # dropped, not truncated: a cut answer would teach the model not to stop
                continue
            examples.append(ex)
    return examples, too_long


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint in output_dir")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

    from .hf import load_base_model, load_tokenizer

    set_seed(cfg["seed"])
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    tok = load_tokenizer(cfg["model_name"], "right")
    train_recs = select(read_jsonl(cfg["train_file"]), cfg, cfg["max_per_dialect"], cfg["seed"])
    dev_recs = select(read_jsonl(cfg["dev_file"]), cfg, 0, cfg["seed"])[: cfg["max_dev_examples"]]
    train_ds, long_train = encode_all(tok, train_recs, cfg)
    dev_ds, long_dev = encode_all(tok, dev_recs, cfg)
    n_tokens = sum(len(x["input_ids"]) for x in train_ds)
    print(f"train: {len(train_ds)} examples ({n_tokens} tokens, {long_train} dropped as too long); "
          f"dev: {len(dev_ds)} ({long_dev} dropped)")

    use_cuda = torch.cuda.is_available()
    model = load_base_model(cfg["model_name"], cfg["load_in_4bit"])
    model.config.use_cache = False
    gc_kwargs = {"use_reentrant": False}
    if cfg["load_in_4bit"]:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=cfg["gradient_checkpointing"],
            gradient_checkpointing_kwargs=gc_kwargs)
    elif cfg["gradient_checkpointing"]:
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["lora_target_modules"], bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    per_step = cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"]
    total_steps = cfg["max_steps"] if cfg["max_steps"] > 0 else \
        math.ceil(len(train_ds) / per_step) * cfg["num_train_epochs"]
    # transformers 5 replaced group_by_length=True with train_sampling_strategy
    ta_params = inspect.signature(TrainingArguments).parameters
    version_kwargs = ({"group_by_length": True} if "group_by_length" in ta_params
                      else {"train_sampling_strategy": "group_by_length"})
    targs = TrainingArguments(
        **version_kwargs,
        output_dir=str(out / "checkpoints"),
        num_train_epochs=cfg["num_train_epochs"],
        max_steps=cfg["max_steps"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg["lr_scheduler_type"],
        warmup_steps=max(1, round(cfg["warmup_ratio"] * total_steps)),
        weight_decay=cfg["weight_decay"],
        max_grad_norm=cfg["max_grad_norm"],
        optim=cfg["optim"],
        fp16=cfg["fp16"] and use_cuda,
        gradient_checkpointing=cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs=gc_kwargs,
        logging_steps=cfg["logging_steps"],
        eval_strategy="steps",
        eval_steps=cfg["eval_steps"],
        save_strategy="steps",
        save_steps=cfg["save_steps"],
        save_total_limit=cfg["save_total_limit"],
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        remove_unused_columns=False,
        dataloader_num_workers=2 if use_cuda else 0,
        report_to="none",
        seed=cfg["seed"],
    )
    trainer = Trainer(
        model=model, args=targs, train_dataset=train_ds, eval_dataset=dev_ds,
        data_collator=DataCollatorForSeq2Seq(tok, padding="longest", label_pad_token_id=-100,
                                             pad_to_multiple_of=8),
    )
    has_ckpt = any((out / "checkpoints").glob("checkpoint-*"))
    result = trainer.train(resume_from_checkpoint=True if (args.resume and has_ckpt) else None)

    adapter_dir = out / "adapter"
    trainer.save_model(str(adapter_dir))  # best checkpoint by dev loss
    tok.save_pretrained(str(adapter_dir))
    summary = {
        "config": cfg,
        "train_examples": len(train_ds), "train_tokens": n_tokens, "dev_examples": len(dev_ds),
        "dropped_too_long": {"train": long_train, "dev": long_dev},
        "train_metrics": result.metrics,
        "best_eval_loss": trainer.state.best_metric,
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if use_cuda else None,
        "gpu": torch.cuda.get_device_name(0) if use_cuda else "cpu",
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (out / "pip_freeze.txt").write_text(freeze, encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2))
    print(f"adapter saved to {adapter_dir}")


if __name__ == "__main__":
    main()
