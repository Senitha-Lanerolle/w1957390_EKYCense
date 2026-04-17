"""Name preprocessing: validation, normalization, and tokenization utilities."""
from __future__ import annotations

import re
from typing import Optional


def is_valid_person_name(name: str) -> bool:
    """Check whether *name* looks like a plausible person name.

    Returns ``False`` for garbage strings, IDs, single-token inputs,
    or strings that are too short/long.
    """
    if not name:
        return False

    name = str(name).strip()

    if len(name) < 6 or len(name) > 120:
        return False

    if sum(ch.isalpha() for ch in name) < 4:
        return False

    tokens = [t for t in re.split(r"[\s\-]+", name) if t]
    if len(tokens) < 2:
        return False

    short_tokens = sum(1 for t in tokens if len(t) <= 3)
    if short_tokens == len(tokens):
        return False
    if short_tokens >= 2 and len(name) < 12:
        return False

    for t in tokens:
        if re.fullmatch(r"\d+", t):
            return False
        if re.search(r"\d", t) and re.fullmatch(r"[A-Za-z0-9]+", t):
            return False

    non_letters = sum(not ch.isalpha() for ch in name)
    if non_letters / max(1, len(name)) > 0.6:
        return False

    return True


def normalize_for_contains(s: str) -> str:
    """Lowercase, collapse whitespace — used for substring searches."""
    s = str(s).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def normalize_for_exact(s: str) -> str:
    """Stricter normalization: strips punctuation on top of contains-norm."""
    s = normalize_for_contains(s)
    s = re.sub(r"[\.,'\"`'\u201c\u201d()\[\]{}]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def tokenize_name(s: str) -> list[str]:
    """Split a name into lowercase tokens on whitespace / hyphens."""
    s = str(s).strip().lower()
    return [t for t in re.split(r"[\s\-]+", s) if t]


def first_last_tokens(s: str) -> tuple[str, str]:
    """Return ``(first_token, last_token)`` for a name string."""
    toks = tokenize_name(s)
    if not toks:
        return "", ""
    if len(toks) == 1:
        return toks[0], toks[0]
    return toks[0], toks[-1]


def normalize_country(c: Optional[str]) -> Optional[str]:
    """Normalize a country string to a lowercase ISO-like code."""
    if not c:
        return None
    t = c.strip().lower()

    if t in {"sri lanka", "sri-lanka", "lk"}:
        return "lk"

    if len(t) == 2 and t.isalpha():
        return t

    return t
