"""Translate a test file with a prompted model, a QLoRA adapter, or a trivial baseline.

    # few-shot prompting baseline (4-bit on a GPU)
    python -m dialect_msa.generate --model Qwen/Qwen2.5-7B-Instruct --shots 5 \
        --data data/processed/test_small.jsonl --train data/processed/train.jsonl \
        --out outputs/preds/qwen2.5-7b_5shot.jsonl

    # fine-tuned model: base + adapter, zero-shot prompt (the training format)
    python -m dialect_msa.generate --model Qwen/Qwen2.5-1.5B-Instruct \
        --adapter outputs/qwen2.5-1.5b-qlora/adapter --data data/processed/test_small.jsonl \
        --out outputs/preds/qwen2.5-1.5b-qlora.jsonl

    # floor: copy the dialect input unchanged (needs no GPU)
    python -m dialect_msa.generate --model copy-source --data data/processed/test_small.jsonl \
        --out outputs/preds/copy-source.jsonl

Decoding is greedy. Output is written batch by batch; rerunning the same command
skips sentences already in --out, so an interrupted Kaggle session can resume.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .prompts import ShotPicker, build_messages, clean_output, render


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _csv(value: str | None) -> set[str]:
    return {v.strip() for v in value.split(",") if v.strip()} if value else set()


def load_model(model_name: str, adapter: str | None, load_in_4bit: bool, trust_remote_code: bool):
    from .hf import load_base_model, load_tokenizer

    tok = load_tokenizer(model_name, "left", trust_remote_code)
    model = load_base_model(model_name, load_in_4bit, trust_remote_code)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face model id, or 'copy-source'")
    ap.add_argument("--adapter", help="LoRA adapter folder from train_qlora")
    ap.add_argument("--data", required=True, help="JSONL to translate (e.g. test_small.jsonl)")
    ap.add_argument("--train", help="train.jsonl, source of few-shot examples")
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--corpora", help="comma list to keep, e.g. madar26,dial2msa")
    ap.add_argument("--dialects", help="comma list to keep, e.g. AMM,SAL,JOR")
    ap.add_argument("--limit", type=int, default=0, help="first N records only (smoke tests)")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--no_4bit", action="store_true", help="load in fp16 instead of 4-bit")
    ap.add_argument("--no_dialect_label", action="store_true",
                    help="say 'Arabic dialect' instead of naming the dialect in the prompt")
    ap.add_argument("--chat_template_kwargs", default="{}",
                    help='JSON passed to apply_chat_template, e.g. \'{"enable_thinking": false}\' for Qwen3')
    ap.add_argument("--trust_remote_code", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    data = read_jsonl(args.data)
    corpora, dialects = _csv(args.corpora), _csv(args.dialects)
    data = [r for r in data if (not corpora or r["corpus"] in corpora)
            and (not dialects or r["dialect"] in dialects)]
    if args.limit:
        data = data[: args.limit]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [r for r in data if r["id"] not in done]
    print(f"{len(data)} records, {len(done)} already in {out}, {len(todo)} to translate")
    if not todo:
        return

    meta = {"model": args.model, "adapter": args.adapter, "shots": args.shots}
    if args.model == "copy-source":
        with open(out, "a", encoding="utf-8") as f:
            for r in todo:
                f.write(json.dumps({**r, "hyp": r["src"], "raw_output": r["src"], **meta},
                                   ensure_ascii=False) + "\n")
        return

    import torch

    if args.shots and not args.train:
        ap.error("--shots needs --train")
    picker = ShotPicker(read_jsonl(args.train) if args.shots else [], args.shots, seed=args.seed)
    template_kwargs = json.loads(args.chat_template_kwargs)
    model, tok = load_model(args.model, args.adapter, not args.no_4bit, args.trust_remote_code)
    device = next(model.parameters()).device

    prompts = {}
    for r in todo:
        dialect = None if args.no_dialect_label else r["dialect"]
        prompts[r["id"]] = render(tok, build_messages(r["src"], dialect, picker(r)), True, template_kwargs)
    print("example prompt:\n" + prompts[todo[0]["id"]])
    # longest first: padding stays small and an out-of-memory error shows up at once
    todo.sort(key=lambda r: len(prompts[r["id"]]), reverse=True)

    eos = {tok.eos_token_id} | set(_as_list(getattr(model.generation_config, "eos_token_id", None)))
    start = time.time()
    with open(out, "a", encoding="utf-8") as f:
        for b in range(0, len(todo), args.batch_size):
            batch = todo[b: b + args.batch_size]
            enc = tok([prompts[r["id"]] for r in batch], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                     temperature=None, top_p=None, top_k=None,
                                     eos_token_id=sorted(e for e in eos if e is not None),
                                     pad_token_id=tok.pad_token_id)
            texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for r, text in zip(batch, texts):
                f.write(json.dumps({**r, "hyp": clean_output(text), "raw_output": text, **meta},
                                   ensure_ascii=False) + "\n")
            f.flush()
            n = b + len(batch)
            rate = n / (time.time() - start)
            print(f"{n}/{len(todo)}  {rate:.1f} sent/s  eta {(len(todo) - n) / rate / 60:.1f} min", flush=True)


def _as_list(x):
    if x is None:
        return []
    return list(x) if isinstance(x, (list, tuple, set)) else [x]


if __name__ == "__main__":
    main()
