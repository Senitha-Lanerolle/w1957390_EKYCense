"""Identity gate: prevents family-member false MATCHes by verifying
first-name / last-name alignment between query and candidate."""
from __future__ import annotations

import jellyfish

from packages.infra.config import settings
from packages.preprocessing.normalization import tokenize_name


def _jaro_winkler(a: str, b: str) -> float:
    """Jaro-Winkler similarity, safely handling empty strings."""
    return float(jellyfish.jaro_winkler_similarity(a, b)) if a and b else 0.0


def _is_initial(tok: str) -> bool:
    """Return True if *tok* is a single-letter initial (e.g. 'V' or 'V.')."""
    tok = tok.strip().lower().replace(".", "")
    return len(tok) == 1 and tok.isalpha()


def _initial_of(tok: str) -> str:
    """Extract the first character of a token as a lowercase letter."""
    tok = tok.strip().lower()
    return tok[0] if tok else ""


def same_identity_gate(
    qname: str,
    cand_name: str,
    lex_score: float,
    sem_score: float,
    fuzzy_score: float,
) -> str:
    """Determine whether *qname* and *cand_name* refer to the same person.

    Supports surname-first formats (e.g. 'Putin Vladimir Vladimirovich'),
    initials in query (e.g. 'V. Putin'), and guards against family-member
    false MATCHes.

    Returns
    -------
    str
        One of ``"MATCH"``, ``"PARTIAL_MATCH"``, or ``"NO_MATCH"``.
    """
    qt = tokenize_name(qname)
    ct = tokenize_name(cand_name)

    if len(qt) < 2 or len(ct) < 2:
        return "NO_MATCH"

    # Surname check — query surname is assumed to be the last token.
    q_surname = qt[-1]
    c_surname_best = max(_jaro_winkler(q_surname, t) for t in ct)

    surname_ok = c_surname_best >= 0.92
    if not surname_ok:
        if fuzzy_score >= settings.PARTIAL_THRESHOLD and (
            sem_score >= 0.80 or lex_score >= 0.85
        ):
            return "PARTIAL_MATCH"
        return "NO_MATCH"

    # Given-name / initial check.
    q_first = qt[0].strip().lower()

    if _is_initial(q_first):
        q_init = q_first.replace(".", "")
        given_init_match = any(
            _initial_of(t) == q_init for t in ct if t != q_surname
        )
        if not given_init_match:
            if sem_score >= 0.90 and lex_score >= 0.80:
                return "PARTIAL_MATCH"
            return "NO_MATCH"
    else:
        given_best = max(_jaro_winkler(q_first, t) for t in ct)
        if given_best < 0.88:
            if sem_score >= 0.90 and lex_score >= 0.80:
                return "PARTIAL_MATCH"
            return "NO_MATCH"

    # Final decision.
    if (fuzzy_score >= settings.MATCH_THRESHOLD) and (
        sem_score >= 0.86 or (lex_score >= 0.93 and sem_score >= 0.80)
    ):
        return "MATCH"

    if fuzzy_score >= settings.PARTIAL_THRESHOLD and (
        sem_score >= 0.70 or lex_score >= 0.78
    ):
        return "PARTIAL_MATCH"

    return "NO_MATCH"
