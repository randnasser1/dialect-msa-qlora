"""Arabic text helpers: Buckwalter transliteration and light normalization."""
from __future__ import annotations

import re
import unicodedata

# Standard Buckwalter -> Arabic script.
BW2AR = {
    "'": "ء", "|": "آ", ">": "أ", "&": "ؤ", "<": "إ", "}": "ئ",
    "A": "ا", "b": "ب", "p": "ة", "t": "ت", "v": "ث", "j": "ج",
    "H": "ح", "x": "خ", "d": "د", "*": "ذ", "r": "ر", "z": "ز",
    "s": "س", "$": "ش", "S": "ص", "D": "ض", "T": "ط", "Z": "ظ",
    "E": "ع", "g": "غ", "_": "ـ", "f": "ف", "q": "ق", "k": "ك",
    "l": "ل", "m": "م", "n": "ن", "h": "ه", "w": "و", "Y": "ى",
    "y": "ي", "F": "ً", "N": "ٌ", "K": "ٍ", "a": "َ", "u": "ُ",
    "i": "ِ", "~": "ّ", "o": "ْ", "`": "ٰ", "{": "ٱ",
}
# ASCII letters that are not Buckwalter. A token containing one is Latin text
# (acronyms such as "USB" or "LMD" in PADIC) and is left as it is.
_NON_BW_LETTERS = set("BCGIJLMOPQRUVWXce")

_DIACRITICS = re.compile("[ً-ْٰ]")
_TATWEEL = "ـ"
_ALEF_VARIANTS = re.compile("[آأإٱ]")
_PUNCT = re.compile(r"[^\w\s]|_", re.UNICODE)
_SPACES = re.compile(r"\s+")


def _fold_presentation_forms(text: str) -> str:
    """Map Arabic presentation forms (U+FB50-FDFF, U+FE70-FEFF) to base letters."""
    out = []
    for ch in text:
        cp = ord(ch)
        if 0xFB50 <= cp <= 0xFDFF or 0xFE70 <= cp <= 0xFEFE:
            out.append(unicodedata.normalize("NFKC", ch))
        else:
            out.append(ch)
    return "".join(out)


def clean_whitespace(text: str) -> str:
    text = text.replace("﻿", "").replace(" ", " ")
    return _SPACES.sub(" ", text).strip()


def buckwalter_to_arabic(text: str) -> str:
    """Convert Buckwalter transliteration to Arabic script, token by token.

    Arabic characters already present (PADIC mixes some in) pass through,
    and presentation forms are folded to base letters.
    """
    tokens = []
    for tok in clean_whitespace(text).split(" "):
        if any(ch in _NON_BW_LETTERS for ch in tok):
            tokens.append(tok)
        else:
            tokens.append("".join(BW2AR.get(ch, ch) for ch in tok))
    return clean_whitespace(_fold_presentation_forms(" ".join(tokens)))


def normalize_arabic(text: str) -> str:
    """Light orthographic normalization used for the *_norm metrics.

    Removes diacritics and tatweel, unifies alef forms, and maps alef maksura
    to ya and ta marbuta to ha. These spellings vary freely in dialectal
    writing, so the normalized scores ignore them.
    """
    text = _fold_presentation_forms(text)
    text = _DIACRITICS.sub("", text).replace(_TATWEEL, "")
    text = _ALEF_VARIANTS.sub("ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    return clean_whitespace(text)


def match_key(text: str) -> str:
    """Aggressive key for duplicate and leakage detection (not for scoring)."""
    return _SPACES.sub(" ", _PUNCT.sub(" ", normalize_arabic(text).lower())).strip()
