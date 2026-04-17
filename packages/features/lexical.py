"""Lexical similarity features for name-pair comparison."""
from __future__ import annotations

import jellyfish
from rapidfuzz import fuzz


def lexical_features(a: str, b: str) -> dict[str, float]:
    """Compute a dictionary of lexical similarity features between two name strings.

    Returns keys: len_a, len_b, len_diff, tok_jaccard, fuzz_ratio,
    fuzz_wratio, tok_sort, tok_set, ascii_ratio, jaro_winkler, lev_sim.
    """
    a = a.strip()
    b = b.strip()

    len_a = len(a)
    len_b = len(b)
    len_diff = abs(len_a - len_b)

    ta = {t for t in a.lower().split() if t}
    tb = {t for t in b.lower().split() if t}
    tok_jaccard = (len(ta & tb) / len(ta | tb)) if (ta or tb) else 0.0

    fuzz_ratio = fuzz.ratio(a, b) / 100.0
    fuzz_wratio = fuzz.WRatio(a, b) / 100.0
    tok_sort = fuzz.token_sort_ratio(a, b) / 100.0
    tok_set = fuzz.token_set_ratio(a, b) / 100.0

    ascii_ratio = sum(1 for ch in a if ord(ch) < 128) / max(1, len_a)

    jaro_winkler = float(jellyfish.jaro_winkler_similarity(a.lower(), b.lower()))
    dist = jellyfish.levenshtein_distance(a.lower(), b.lower())
    lev_sim = 1.0 - (dist / max(1, max(len_a, len_b)))

    return {
        "len_a": float(len_a),
        "len_b": float(len_b),
        "len_diff": float(len_diff),
        "tok_jaccard": float(tok_jaccard),
        "fuzz_ratio": float(fuzz_ratio),
        "fuzz_wratio": float(fuzz_wratio),
        "tok_sort": float(tok_sort),
        "tok_set": float(tok_set),
        "ascii_ratio": float(ascii_ratio),
        "jaro_winkler": float(jaro_winkler),
        "lev_sim": float(lev_sim),
    }
