"""Explainability: build human-readable explanation dicts for the API response."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def build_explanation(
    decision: str,
    risk_level: str,
    matches: list[dict[str, Any]],
) -> dict[str, Any]:
    """Provides a flat, human-readable summary of the verification decision.

    This function serves as the base layer for automated and manual review summaries,
    ensuring backward compatibility with legacy reporting consumers.
    """
    top = matches[0] if matches else None

    if decision == "MATCH":
        summary = "Strong match found against a watchlist entry. Manual compliance review required."
        action = "Reject onboarding unless compliance clears this as a false positive."
    elif decision == "PARTIAL_MATCH":
        summary = "Potential match detected (partial similarity). Human review is required."
        action = "Mark IN_REVIEW and verify supporting details (DOB, document number, address)."
    else:
        summary = "No meaningful matches found in screening datasets."
        action = "Proceed with standard onboarding checks."

    return {
        "summary": summary,
        "risk_level": risk_level,
        "recommended_action": action,
    }


def build_production_explanation(
    decision: str,
    risk_level: str,
    matches: list[dict[str, Any]],
    engine_flags: dict[str, Any],
    reason_code: str = "N/A",
    engine_version: str = "v3"
) -> dict[str, Any]:
    """
    Produce a premium structured explanation payload (Stripe-level interpretability).
    Handles uncertainty mapping, decision layering, and ranking justification.
    """
    top = matches[0] if matches else None
    
    # 1. Uncertainty Mapping (Standardized Enum)
    uncertainty_type = "NONE"
    if engine_flags.get("is_ambiguous"):
        uncertainty_type = "COMMON_NAME_COLLISION"
    elif engine_flags.get("identity_match_fail"):
        uncertainty_type = "CONFLICTING_SIGNALS"
    elif engine_flags.get("promotion_applied"):
        uncertainty_type = "POLICY_REVIEW_REQUIRED"
    elif engine_flags.get("is_cross_script"):
        uncertainty_type = "CROSS_SCRIPT_VARIANCE"
    elif not top or (top.get("lexical_similarity", 0) < 0.5 and top.get("semantic_similarity", 0) < 0.5):
        uncertainty_type = "INSUFFICIENT_EVIDENCE"

    # 2. Decision Layers
    model_assessment = "LOW_SIMILARITY"
    if top:
        score = top.get("fuzzy_score", 0)
        if score > 0.8: model_assessment = "HIGH_SIMILARITY"
        elif score > 0.4: model_assessment = "MODERATE_SIMILARITY"

    policy_decision = "AUTO_CLEAR"
    if reason_code != "AUTO_CLEAR":
        policy_decision = "REVIEW_REQUIRED" if decision in ("MATCH", "PARTIAL_MATCH") else "AUTO_FLAG"

    # 3. Drivers & Risks
    drivers = []
    risks = []
    
    if top:
        if top.get("lexical_similarity") > 0.9:
            drivers.append({"label": "Exact Token Match", "description": "High lexical overlap in name components."})
        if top.get("semantic_similarity") > 0.8:
            drivers.append({"label": "Semantic Alignment", "description": "Names are semantically similar across scripts/variations."})
        
        if uncertainty_type == "COMMON_NAME_COLLISION":
            risks.append({"label": "Frequent Name", "description": "This name appears frequently in global datasets; high false-positive risk."})
        if uncertainty_type == "CROSS_SCRIPT_VARIANCE":
            risks.append({"label": "Transliteration Variance", "description": "Match detected across different scripts (e.g., Arabic-Latin)."})

    # 4. Recommended Action
    if decision == "MATCH":
        rec_action = f"Immediate escalation required. Verify {top.get('matched_name')} status in {top.get('dataset')}."
    elif decision == "PARTIAL_MATCH":
        rec_action = "Manual identity verification: check DOB or secondary identifiers to resolve ambiguity."
    else:
        rec_action = "No action required. Risk is within acceptable thresholds."

    # 5. Ranking Reason (Hybrid)
    ranking_reason = {
        "summary": "No candidates found" if not top else f"Rank 1 chosen due to superior { 'lexical' if top.get('lexical_similarity') > top.get('semantic_similarity') else 'semantic' } alignment.",
        "data_points": [
            f"Fuzzy score: {round(top.get('fuzzy_score', 0), 3)}" if top else "N/A",
            f"Reason code: {reason_code}"
        ],
        "feature_basis": ["lexical_similarity", "semantic_similarity", "fuzzy_score"]
    }
    if len(matches) > 1:
        rank1 = matches[0]
        rank2 = matches[1]
        diff = rank1.get("fuzzy_score", 0) - rank2.get("fuzzy_score", 0)
        ranking_reason["data_points"].append(f"Confidence gap over Rank 2: {round(diff, 3)}")

    return {
        "summary": build_explanation(decision, risk_level, matches)["summary"],
        "decision_layers": {
            "model_assessment": model_assessment,
            "policy_decision": policy_decision,
            "final_outcome": decision
        },
        "uncertainty_type": uncertainty_type,
        "drivers": drivers,
        "risks": risks,
        "recommended_action": rec_action,
        "ranking_reason": ranking_reason,
        "metadata": {
            "schema_version": "1.0",
            "engine_version": engine_version,
            "generated_at": datetime.now(timezone.utc).isoformat()
        }
    }
