"""Verify route — POST /api/v1/verify-name."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from packages.core.schemas.verify import VerifyRequest, VerifyResponse
from apps.api.verify_service import verify_name

router = APIRouter(tags=["verification"])


def _build_analyst_summary(
    full_name: str,
    country: str | None,
    decision: str,
    risk_level: str,
    top_hits: list[dict[str, Any]],
) -> dict[str, Any]:
    """Human-readable analyst summary nested under explanation.analyst_summary."""
    country = country or ""
    count = len(top_hits or [])
    top = top_hits[0] if count else None

    def fmt_pct(x: Any) -> str:
        try:
            return f"{float(x) * 100:.0f}%"
        except Exception:
            return "N/A"

    signals: dict[str, Any] = {
        "decision": decision,
        "risk_level": risk_level,
        "match_count": count,
        "country": country,
    }

    if decision == "NO_MATCH":
        summary = (
            f"No watchlist matches found for '{full_name}' ({country}). "
            f"Decision: NO_MATCH. Risk: {risk_level}. "
            "You may proceed with standard onboarding checks."
        )
        return {
            "summary": summary,
            "recommended_action": "Proceed with onboarding",
            "signals": signals,
            "top_match": None,
        }

    if not top:
        summary = (
            f"Potential match detected for '{full_name}' ({country}). "
            f"Decision: {decision}. Risk: {risk_level}. Manual review recommended."
        )
        return {
            "summary": summary,
            "recommended_action": "Manual review",
            "signals": signals,
            "top_match": None,
        }

    matched_name = top.get("matched_name") or "Unknown"
    dataset = top.get("dataset") or "Unknown dataset"
    lex = top.get("lexical_similarity")
    sem = top.get("semantic_similarity")
    fuzzy = top.get("fuzzy_score")

    top_match = {
        "matched_name": matched_name,
        "dataset": dataset,
        "lexical_similarity": lex,
        "semantic_similarity": sem,
        "fuzzy_score": fuzzy,
        "lexical_pct": fmt_pct(lex),
        "semantic_pct": fmt_pct(sem),
        "fuzzy_pct": fmt_pct(fuzzy),
    }

    summary = (
        f"Potential watchlist match for '{full_name}' ({country}). "
        f"Decision: {decision}. Risk: {risk_level}. "
        f"Top match: '{matched_name}' from {dataset}. "
        f"Scores — lexical: {fmt_pct(lex)}, semantic: {fmt_pct(sem)}, fuzzy: {fmt_pct(fuzzy)}. "
        f"Total matches returned: {count}. "
        "Recommended action: Analyst review and confirm true/false positive."
    )

    return {
        "summary": summary,
        "recommended_action": "Analyst review",
        "signals": signals,
        "top_match": top_match,
    }


def _coerce_verify_response(result: Any) -> VerifyResponse:
    """Normalize verify_name return value to VerifyResponse."""
    if isinstance(result, VerifyResponse):
        return result
    if isinstance(result, dict):
        return VerifyResponse.model_validate(result)
    if hasattr(result, "model_dump"):
        return VerifyResponse.model_validate(result.model_dump())
    if hasattr(result, "dict"):
        return VerifyResponse.model_validate(result.dict())  # type: ignore[no-untyped-call]
    raise TypeError(f"verify_name returned unsupported type: {type(result)!r}")


@router.post("/verify-name", response_model=VerifyResponse)
def verify_endpoint(payload: VerifyRequest) -> VerifyResponse:
    """Run name verification against the sanctions dataset."""
    vr = _coerce_verify_response(verify_name(payload))

    top_as_dicts = [h.model_dump() for h in vr.top_hits]
    analyst_summary = _build_analyst_summary(
        payload.full_name,
        payload.country,
        vr.decision,
        vr.risk_level,
        top_as_dicts,
    )

    base_explanation = dict(vr.explanation) if isinstance(vr.explanation, dict) else {}
    merged_explanation = {**base_explanation, "analyst_summary": analyst_summary}

    return VerifyResponse(
        query=vr.query,
        decision=vr.decision,
        risk_level=vr.risk_level,
        top_hits=vr.top_hits,
        explanation=merged_explanation,
        case_id=vr.case_id,
        matches=list(vr.top_hits),
    )
