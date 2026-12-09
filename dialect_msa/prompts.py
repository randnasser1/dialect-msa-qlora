"""Prompt construction, shared by the prompting baselines and QLoRA training.

The fine-tuned model is trained on exactly the zero-shot prompt the baselines
use, so "0-shot base model" vs "0-shot fine-tuned model" is a fair comparison.
"""
from __future__ import annotations

import random
import re
from collections import defaultdict

from .corpora import dialect_name

SYSTEM = "You translate Arabic dialects into Modern Standard Arabic (MSA)."


def instruction(src: str, dialect: str | None) -> str:
    variety = f"{dialect_name(dialect)} sentence" if dialect else "Arabic dialect sentence"
    return (f"Translate this {variety} into Modern Standard Arabic. "
            f"Reply with the translation only.\n\n{src}")


def build_messages(src: str, dialect: str | None, shots: list[dict] = ()) -> list[dict]:
    """Chat messages: system, then one user/assistant turn per few-shot example."""
    messages = [{"role": "system", "content": SYSTEM}]
    for ex in shots:
        messages.append({"role": "user", "content": instruction(ex["src"], dialect and ex["dialect"])})
        messages.append({"role": "assistant", "content": ex["refs"][0]})
    messages.append({"role": "user", "content": instruction(src, dialect)})
    return messages


def _plain_format(messages: list[dict], add_generation_prompt: bool) -> str:
    """Fallback for tokenizers without a chat template (base models)."""
    parts = []
    for m in messages:
        if m["role"] == "system":
            parts.append(m["content"])
        elif m["role"] == "user":
            parts.append(f"### Input:\n{m['content']}")
        else:
            parts.append(f"### MSA:\n{m['content']}")
    text = "\n\n".join(parts)
    return text + "\n\n### MSA:\n" if add_generation_prompt else text


def render(tokenizer, messages: list[dict], add_generation_prompt: bool,
           chat_template_kwargs: dict | None = None) -> str:
    """Apply the model's chat template; merge the system turn if the template rejects it."""
    if not getattr(tokenizer, "chat_template", None):
        text = _plain_format(messages, add_generation_prompt)
        return (tokenizer.bos_token or "") + text
    kwargs = dict(chat_template_kwargs or {})
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=add_generation_prompt, **kwargs)
    except Exception:  # e.g. Gemma-style templates: "System role not supported"
        merged = [dict(m) for m in messages if m["role"] != "system"]
        merged[0]["content"] = f"{messages[0]['content']}\n\n{merged[0]['content']}"
        return tokenizer.apply_chat_template(merged, tokenize=False,
                                             add_generation_prompt=add_generation_prompt, **kwargs)


def encode_for_training(tokenizer, src: str, tgt: str, dialect: str | None,
                        chat_template_kwargs: dict | None = None) -> dict:
    """input_ids/labels where only the answer (and its end-of-turn token) carries loss."""
    messages = build_messages(src, dialect)
    prompt = render(tokenizer, messages, True, chat_template_kwargs)
    if getattr(tokenizer, "chat_template", None):
        full = render(tokenizer, messages + [{"role": "assistant", "content": tgt}], False,
                      chat_template_kwargs)
        completion = full[len(prompt):] if full.startswith(prompt) else tgt + tokenizer.eos_token
    else:
        completion = tgt + tokenizer.eos_token
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    return {
        "input_ids": prompt_ids + completion_ids,
        "attention_mask": [1] * (len(prompt_ids) + len(completion_ids)),
        "labels": [-100] * len(prompt_ids) + completion_ids,
    }


_LABEL = re.compile(r"^\s*(?:MSA|Translation|الترجمة|الفصحى|بالفصحى)\s*[:：]\s*", re.IGNORECASE)


_ARABIC_LETTER = re.compile(r"[ء-ي]")
_CJK = re.compile(r"[぀-ヿ一-鿿가-힯]")  # word counts mean nothing without spaces


def _is_intro(line: str) -> bool:
    return (line.endswith((":", "：")) and not _CJK.search(line)
            and (not _ARABIC_LETTER.search(line) or len(line.split()) <= 4))


def clean_output(text: str) -> str:
    """First non-empty line, without a leading label or wrapping quotes.

    A line that ends in a colon, is followed by more text, and has no Arabic or
    at most four words is an introduction ("The sentence in Modern Standard
    Arabic is:", "سأترجمها إلى:"), so the next line is taken instead. Longer
    Arabic lines ending in a colon are kept: they are usually a translation that
    drifts into another language, and the next line is the drift.
    """
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    if not lines:
        return ""
    i = 0
    while i < len(lines) - 1 and _is_intro(lines[i]):
        i += 1
    line = _LABEL.sub("", lines[i]).strip()
    if len(line) > 1 and line[0] == line[-1] and line[0] in "\"'«“":
        line = line[1:-1].strip()
    if line.startswith("«") and line.endswith("»"):
        line = line[1:-1].strip()
    return line


class ShotPicker:
    """k fixed examples per (corpus, dialect), drawn from the training split only.

    Falls back to the same dialect in any corpus, then the same region, then
    anything, so dev-only dialects (e.g. NADI) still get examples.
    """

    def __init__(self, train_records: list[dict], k: int, seed: int = 0, max_chars: int = 200):
        self.k, self.seed = k, seed
        pool = [r for r in train_records if len(r["src"]) <= max_chars and len(r["refs"][0]) <= max_chars]
        self.by = {"cd": defaultdict(list), "d": defaultdict(list), "r": defaultdict(list)}
        for r in sorted(pool, key=lambda r: r["id"]):
            self.by["cd"][(r["corpus"], r["dialect"])].append(r)
            self.by["d"][r["dialect"]].append(r)
            self.by["r"][r["region"]].append(r)
        self.all = sorted(pool, key=lambda r: r["id"])
        self.cache: dict = {}

    def __call__(self, rec: dict) -> list[dict]:
        if self.k <= 0:
            return []
        key = (rec["corpus"], rec["dialect"])
        if key not in self.cache:
            for cands in (self.by["cd"].get(key), self.by["d"].get(rec["dialect"]),
                          self.by["r"].get(rec["region"]), self.all):
                if cands and len(cands) >= self.k:
                    break
            self.cache[key] = random.Random(f"{self.seed}-{key}").sample(cands, min(self.k, len(cands)))
        return self.cache[key]
