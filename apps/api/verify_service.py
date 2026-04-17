"""Verification Orchestrator: High-level service for composing screening logic.

This module coordinates the screening workflow by delegating domain logic to 
specialized packages (preprocessing, features, reasoning).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from packages.core.schemas.verify import CandidateHit, VerifyRequest, VerifyResponse
from packages.data.db import db_session
from packages.data.repositories.case_repo import create_case
from packages.features.lexical import lexical_features
from packages.features.semantic import semantic_cosine_batch
from packages.infra.config import settings
from packages.infra.logging import get_logger
from packages.models.model_store import get_embedder, get_hybrid_model
from packages.preprocessing.normalization import (
    first_last_tokens,
    is_valid_person_name,
    normalize_country,
    normalize_for_contains,
    normalize_for_exact,
    tokenize_name,
)
from packages.reasoning.fuzzy_engine import fuzzy_score_and_decision
from packages.reasoning.identity_gate import same_identity_gate

logger = get_logger(__name__)


# Backend Singletons
_baseline_engine = None

def get_baseline_engine():
    """Lazy initialization of the Qdrant + Cross-Encoder engine."""
    global _baseline_engine
    if _baseline_engine is None:
        from src.screening.baseline_engine import EkycenseBaselineEngine
        try:
            _baseline_engine = EkycenseBaselineEngine(
                threshold_manifest_path=settings.THRESHOLD_MANIFEST_PATH or None
            )
        except Exception as exc:
            logger.error("Failed to initialize Qdrant Engine: %s", exc)
            # Re-raise as RuntimeError to trigger HTTP 503 instead of silent fallback
            raise RuntimeError(f"Qdrant Backend Unavailable: {exc}")
    return _baseline_engine


# Module-level cache for the sanctions DataFrame
_df: Optional[pd.DataFrame] = None
_df_filtered: Optional[pd.DataFrame] = None


def get_sanctions_df() -> pd.DataFrame:
    """Load the sanctions parquet once and return a pre-filtered DataFrame."""
    global _df, _df_filtered

    if _df is None:
        cols = ["person_id", "name", "name_norm", "countries", "dataset"]
        _df = pd.read_parquet(settings.SANCTIONS_NAMES_PARQUET, columns=cols)
        _df["countries"] = _df["countries"].fillna("").astype(str)
        _df["dataset"] = _df["dataset"].fillna("").astype(str)
        _df["name_norm"] = _df["name_norm"].fillna("").astype(str)
        _df["name"] = _df["name"].fillna("").astype(str)

    if _df_filtered is None:
        tmp = _df.copy()
        tmp = tmp[tmp["name"].apply(is_valid_person_name)].reset_index(drop=True)

        if "name_norm" not in tmp.columns:
            tmp["name_norm"] = tmp["name"].map(normalize_for_contains)
        else:
            tmp["name_norm"] = tmp["name_norm"].map(normalize_for_contains)

        tmp["name_norm_exact"] = tmp["name"].map(normalize_for_exact)
        _df_filtered = tmp

    return _df_filtered



# Candidate pool construction

def _build_candidate_pool(df: pd.DataFrame, qname: str, country: Optional[str]) -> pd.DataFrame:
    """Build a candidate pool that balances recall and speed."""
    cand = df

    if country:
        tmp = df[df["countries"].str.contains(country, na=False, case=False)]
        cand = tmp if len(tmp) > 1000 else df

    q_norm = normalize_for_contains(qname)
    q_tokens = [t for t in re.split(r"[\s\-]+", q_norm) if t]
    q_tokens_long = [t for t in q_tokens if len(t) >= 4]

    _, q_last = first_last_tokens(q_norm)
    surname_tok = q_last if len(q_last) >= 4 else ""

    longest = sorted(q_tokens_long, key=len, reverse=True)[:2]

    token_hits = cand
    if longest:
        for tok in longest:
            col = "name_norm" if "name_norm" in token_hits.columns else "name"
            token_hits = token_hits[token_hits[col].str.contains(tok, na=False, case=False)]

    surname_hits = cand
    if surname_tok:
        col = "name_norm" if "name_norm" in surname_hits.columns else "name"
        surname_hits = surname_hits[surname_hits[col].str.contains(surname_tok, na=False, case=False)]

    pools: list[pd.DataFrame] = []
    if longest and 500 <= len(token_hits) <= 300_000:
        pools.append(token_hits)
    if surname_tok and len(surname_hits) > 0:
        pools.append(surname_hits.head(300_000))

    if pools:
        out = pd.concat(pools, axis=0, ignore_index=True)
        out = out.drop_duplicates(subset=["person_id", "name"], keep="first")
        return out
    return cand



# Hybrid model probability

def _predict_hybrid_proba(hybrid_obj, X: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Return (proba_vec, meta) for the hybrid classifier."""
    meta: dict = {"enabled": False}
    if hybrid_obj is None:
        return np.zeros(len(X), dtype=float), meta

    if isinstance(hybrid_obj, dict):
        clf = hybrid_obj.get("model")
        feature_cols = hybrid_obj.get("feature_cols")
        threshold = hybrid_obj.get("threshold")
        meta = {
            "enabled": clf is not None,
            "feature_cols": list(feature_cols) if feature_cols else list(X.columns),
            "threshold": float(threshold) if threshold is not None else None,
        }
        if clf is None or not hasattr(clf, "predict_proba"):
            return np.zeros(len(X), dtype=float), meta

        X_use = X.copy()
        if feature_cols:
            for c in feature_cols:
                if c not in X_use.columns:
                    X_use[c] = 0.0
            X_use = X_use[list(feature_cols)]
        try:
            proba = clf.predict_proba(X_use)[:, 1]
            return np.asarray(proba, dtype=float), meta
        except Exception:
            return np.zeros(len(X), dtype=float), meta

    if hasattr(hybrid_obj, "predict_proba"):
        meta = {"enabled": True, "feature_cols": list(X.columns), "threshold": None}
        try:
            proba = hybrid_obj.predict_proba(X)[:, 1]
            return np.asarray(proba, dtype=float), meta
        except Exception:
            return np.zeros(len(X), dtype=float), meta

    return np.zeros(len(X), dtype=float), meta


_CANONICAL_DECISIONS = frozenset({"MATCH", "PARTIAL_MATCH", "NO_MATCH"})
_QDRANT_SCREENING_TO_API = {
    "AUTO_MATCH": "MATCH",
    "REVIEW": "PARTIAL_MATCH",
    "NO_MATCH": "NO_MATCH",
}


def normalize_api_decision(raw: str) -> str:
    """Map Qdrant / internal screening labels to the canonical API vocabulary.

    Canonical values: MATCH, PARTIAL_MATCH, NO_MATCH (legacy path already uses these).
    """
    s = (raw or "").strip()
    if s in _CANONICAL_DECISIONS:
        return s
    mapped = _QDRANT_SCREENING_TO_API.get(s)
    if mapped is not None:
        return mapped
    logger.warning("Unknown verify decision %r; mapping to PARTIAL_MATCH", raw)
    return "PARTIAL_MATCH"


def _risk_from_decision(decision: str) -> str:
    """Risk tier from canonical decision (MATCH / PARTIAL_MATCH / NO_MATCH)."""
    return {"MATCH": "HIGH", "PARTIAL_MATCH": "MEDIUM"}.get(decision, "LOW")


def _audit_log(payload: VerifyRequest, resp: VerifyResponse) -> Optional[int]:
    """Best-effort audit logging; never breaks verification flow.

    Returns the inserted verification_cases.id when persistence succeeds; otherwise None.
    """
    try:
        from datetime import datetime, timedelta
        row_created_at = None
        if settings.DEMO_MODE:
             # Standardize to a fixed recent date for demo uniformity
             row_created_at = datetime(2026, 4, 15, 10, 0, 0)
        
        with db_session() as db:
            row = create_case(
                db,
                full_name=payload.full_name,
                country=normalize_country(payload.country),
                decision=resp.decision,
                risk_level=resp.risk_level,
                request_json=payload.model_dump(),
                response_json=resp.model_dump(),
                created_at=row_created_at
            )
            try:
                db.commit()
            except Exception:
                pass
            return int(row.id)
    except Exception as exc:
        logger.warning("Failed to log audit case: %s", exc, exc_info=True)
    return None


def _response_with_case_id(resp: VerifyResponse, case_id: Optional[int]) -> VerifyResponse:
    if case_id is None:
        return resp
    return resp.model_copy(update={"case_id": case_id})



# Main verify entrypoint

def verify_name(payload: VerifyRequest) -> VerifyResponse:
    """Run the full name-verification pipeline and return a response.
    
    In DEMO_MODE, qdrant_engine is enforced to ensure the highest fidelity.
    """
    backend = settings.VERIFY_BACKEND
    if settings.DEMO_MODE:
        backend = "qdrant_engine"

    # --- Backend Selection ---
    if backend == "qdrant_engine":
        return _verify_name_qdrant(payload)
    
    # --- Legacy Pandas Flow (Fallback/Dev only) ---
    if settings.ENV != "prod" and not settings.DEMO_MODE:
        return _verify_name_legacy(payload)
    
    raise RuntimeError(f"Configured backend '{backend}' is not supported in this environment.")


def _verify_name_qdrant(payload: VerifyRequest) -> VerifyResponse:
    """New Qdrant + Cross-Encoder production-grade flow."""
    engine = get_baseline_engine()
    
    # Run screening with defaults for schema/script (can be extended in payload)
    res = engine.run_screening(
        query_text=payload.full_name,
        schema_filter="Person",
        query_script="Latin",
        is_ambiguous=False
    )

    raw_top_decision = str(res.get("decision") or "NO_MATCH")
    decision = normalize_api_decision(raw_top_decision)
    risk = _risk_from_decision(decision)

    top_hits = []
    for i, c in enumerate(res.get("candidates", [])):
        ce_val = c.get("ce_score")
        sem_val = float(c.get("semantic_score", 0.0))
        lex_val = float(c.get("lexical_score", 0.0))

        if raw_top_decision == "NO_MATCH":
            cand_internal = "NO_MATCH"
        else:
            if ce_val is not None:
                if ce_val >= 0.99:
                    cand_internal = "AUTO_MATCH"
                elif ce_val >= 0.40:
                    cand_internal = "REVIEW"
                else:
                    cand_internal = "NO_MATCH"
            else:
                if sem_val >= 0.88 and lex_val >= 0.90:
                    cand_internal = "AUTO_MATCH"
                elif sem_val >= 0.82 and lex_val >= 0.80:
                    cand_internal = "REVIEW"
                else:
                    cand_internal = "NO_MATCH"

        hit = CandidateHit(
            person_id=str(c.get("entity_id", "")),
            matched_name=str(c.get("text", "")),
            dataset=str(c.get("dataset", "OpenSanctions")),
            lexical_similarity=lex_val,
            semantic_similarity=sem_val,
            fuzzy_score=float(ce_val if ce_val is not None else sem_val),
            decision=normalize_api_decision(cand_internal),
            # Step 3: Populate Alias Metadata
            is_alias=c.get("is_alias"),
            alias_type=c.get("alias_type"),
            primary_name=c.get("primary_name"),
            collection_source=c.get("collection_source"),
        )
        top_hits.append(hit)
        if len(top_hits) >= payload.top_k:
            break

    # Construct response with tracing if EVIDENCE_MODE
    from packages.reasoning.explainability import build_production_explanation

    # Map current decisions for legacy support
    explanation_legacy = res["reason_text"]
    
    # Build enriched production explanation
    explanation = build_production_explanation(
        decision=decision,
        risk_level=risk,
        matches=[h.model_dump() for h in top_hits],
        engine_flags=res.get("flags", {}),
        reason_code=res.get("reason_text", "N/A"),
        engine_version="v3.1-qdrant"
    )
    
    # Preserve legacy field for frontend safety
    explanation["explanation_legacy"] = explanation_legacy
    
    if settings.EVIDENCE_MODE:
        explanation["debug_trace"] = {
            "top_ce_score": res.get("top_ce_score"),
            "latency_notes": f"CE Rerank: {res.get('ce_time', 0):.3f}s",
            "retrieval_count": len(res.get("candidates", []))
        }

    resp = VerifyResponse(
        query={"full_name": payload.full_name, "country": payload.country, "top_k": payload.top_k},
        decision=decision,
        risk_level=risk,
        top_hits=top_hits,
        explanation=explanation,
    )
    return _response_with_case_id(resp, _audit_log(payload, resp))


def _verify_name_legacy(payload: VerifyRequest) -> VerifyResponse:
    """Original pandas-based verification logic."""
    df = get_sanctions_df()
    qname = payload.full_name.strip()
    country = normalize_country(payload.country)

    q_norm_exact = normalize_for_exact(qname)

    # --- Candidate pool ---
    cand = _build_candidate_pool(df, qname, country)

    # --- Exact-match fast path ---
    if len(cand) > 0:
        col = "name_norm_exact" if "name_norm_exact" in cand.columns else "name_norm"
        exact_hits = cand[cand[col] == q_norm_exact]
        if not exact_hits.empty:
            if country:
                exact_country = exact_hits[exact_hits["countries"].str.contains(country, na=False, case=False)]
                if not exact_country.empty:
                    exact_hits = exact_country

            row = exact_hits.iloc[0]
            hit = CandidateHit(
                person_id=str(row["person_id"]),
                matched_name=str(row["name"]),
                dataset=str(row.get("dataset", "")),
                lexical_similarity=1.0,
                semantic_similarity=1.0,
                fuzzy_score=1.0,
                decision="MATCH",
            )
            resp = VerifyResponse(
                query={"full_name": qname, "country": country, "top_k": payload.top_k},
                decision="MATCH",
                risk_level=_risk_from_decision("MATCH"),
                top_hits=[hit],
                explanation={
                    "how_it_works": "Exact normalised match found (fast path).",
                    "thresholds": {"match": settings.MATCH_THRESHOLD, "partial": settings.PARTIAL_THRESHOLD},
                    "note": "Exact path bypasses embedding computation for speed and precision.",
                    "hybrid": {"enabled": False, "threshold": None, "feature_cols": None},
                },
            )
            return _response_with_case_id(resp, _audit_log(payload, resp))

    # --- Reduce large pools ---
    if len(cand) > 200_000:
        _, q_last = first_last_tokens(qname)
        q_last = normalize_for_contains(q_last)

        reduced = None
        if q_last and len(q_last) >= 4 and "name_norm" in cand.columns:
            tmp = cand[cand["name_norm"].str.contains(q_last, na=False, case=False)]
            if len(tmp) >= 500:
                reduced = tmp

        if reduced is None:
            q_toks = [t for t in tokenize_name(qname) if len(t) >= 4]
            q_toks = sorted(q_toks, key=len, reverse=True)
            if q_toks and "name_norm" in cand.columns:
                tmp = cand[cand["name_norm"].str.contains(q_toks[0], na=False, case=False)]
                if len(tmp) >= 500:
                    reduced = tmp

        if reduced is not None:
            cand = reduced
        cand = cand.head(200_000).copy()

    # --- Lexical shortlist via rapidfuzz ---
    names = cand["name"].astype(str).tolist()
    best = process.extract(qname, names, scorer=fuzz.WRatio, limit=5000)
    best = [t for t in best if (t[1] / 100.0) >= 0.35]

    if not best:
        return VerifyResponse(
            query={"full_name": qname, "country": country, "top_k": payload.top_k},
            decision="NO_MATCH",
            risk_level="LOW",
            top_hits=[],
            explanation={
                "how_it_works": "No reasonable lexical candidates found.",
                "thresholds": {"match": settings.MATCH_THRESHOLD, "partial": settings.PARTIAL_THRESHOLD},
                "note": "Try a different spelling or provide a country filter.",
            },
        )

    idx = [i for _, _, i in best]
    cand = cand.iloc[idx].copy().reset_index(drop=True)
    cand["_lex_pref"] = [score / 100.0 for _, score, _ in best]
    cand = cand.sort_values("_lex_pref", ascending=False).head(250).reset_index(drop=True)

    hybrid = get_hybrid_model()

    # --- Semantic batch ---
    top_names = cand["name"].astype(str).tolist()
    sem_sims = semantic_cosine_batch(qname, top_names)

    # --- Feature matrix ---
    import jellyfish

    feats_list: list[dict] = []
    lex_display_list: list[float] = []
    q_tokens_simple = tokenize_name(qname)
    q_first_tok = q_tokens_simple[0] if q_tokens_simple else ""

    for bname, sem in zip(top_names, sem_sims):
        feats = lexical_features(qname, bname)
        feats["embed_cosine"] = float(sem)
        feats["semantic_cosine"] = float(sem)
        feats["lexical_ratio"] = float(feats["fuzz_ratio"])
        feats["token_sort"] = float(feats["tok_sort"])
        feats["token_set"] = float(feats["tok_set"])

        c_tokens_simple = tokenize_name(bname)
        c_first_tok = c_tokens_simple[0] if c_tokens_simple else ""
        feats["first_token_match"] = (
            float(jellyfish.jaro_winkler_similarity(q_first_tok, c_first_tok))
            if q_first_tok and c_first_tok
            else 0.0
        )
        feats_list.append(feats)
        lex_display_list.append(float(feats["fuzz_wratio"]))

    X = pd.DataFrame(feats_list)
    proba_vec, hybrid_meta = _predict_hybrid_proba(hybrid, X)

    # --- Score each candidate ---
    hits: list[tuple[float, CandidateHit]] = []
    for i, row in cand.iterrows():
        bname = str(row["name"])
        sem = float(sem_sims[i])

        fuzzy_score, _ = fuzzy_score_and_decision(lex_display_list[i], sem)
        final_hit_decision = same_identity_gate(
            qname=qname,
            cand_name=bname,
            lex_score=lex_display_list[i],
            sem_score=sem,
            fuzzy_score=float(fuzzy_score),
        )

        rank_score = (
            0.65 * float(fuzzy_score) + 0.35 * float(proba_vec[i])
            if hybrid_meta.get("enabled")
            else float(fuzzy_score)
        )

        hits.append((rank_score, CandidateHit(
            person_id=str(row["person_id"]),
            matched_name=bname,
            dataset=str(row.get("dataset", "")),
            lexical_similarity=lex_display_list[i],
            semantic_similarity=sem,
            fuzzy_score=float(fuzzy_score),
            decision=str(final_hit_decision),
        )))

    hits.sort(key=lambda x: x[0], reverse=True)

    # --- Deduplicate ---
    seen: set[str] = set()
    deduped: list[CandidateHit] = []
    for _, h in hits:
        pid = str(h.person_id)
        if pid in seen:
            continue
        seen.add(pid)
        deduped.append(h)
        if len(deduped) >= max(payload.top_k * 3, 25):
            break

    meaningful = [h for h in deduped if h.decision in {"MATCH", "PARTIAL_MATCH"}]
    top_hits = meaningful[: payload.top_k]

    if not top_hits:
        final_decision = "NO_MATCH"
    elif any(h.decision == "MATCH" for h in top_hits):
        final_decision = "MATCH"
    else:
        final_decision = "PARTIAL_MATCH"

    final_decision = normalize_api_decision(final_decision)
    top_hits_out = [
        h.model_copy(update={"decision": normalize_api_decision(h.decision)}) for h in top_hits
    ]
    risk = _risk_from_decision(final_decision)

    resp = VerifyResponse(
        query={"full_name": qname, "country": country, "top_k": payload.top_k},
        decision=final_decision,
        risk_level=risk,
        top_hits=top_hits_out,
        explanation={
            "how_it_works": (
                "Two-stage search: (1) candidate pool + lexical shortlist, "
                "(2) batch embedding similarity + fuzzy rules, "
                "(3) identity gate prevents false MATCHes."
            ),
            "thresholds": {"match": settings.MATCH_THRESHOLD, "partial": settings.PARTIAL_THRESHOLD},
            "note": "Ranking blends fuzzy_score with hybrid model probability.",
            "hybrid": {
                "enabled": bool(hybrid_meta.get("enabled")),
                "threshold": hybrid_meta.get("threshold"),
                "feature_cols": hybrid_meta.get("feature_cols"),
            },
        },
    )
    return _response_with_case_id(resp, _audit_log(payload, resp))
