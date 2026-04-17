import re

# Person limits are overridden in ``get_schema_top_k`` (freq-based). The Person entry
# here is the default freq=0 policy for reporting/tools that iterate this dict only.
SCHEMA_TOP_K_DEFAULTS = {
    "Person": 50,
    "Company": 150,
    "Organization": 200,
    "Vessel": 200,
    "Security": 100,
    "Address": 100
}

BLOCKED_SCHEMAS = {
    "LegalEntity" # Out-of-scope for standard runtime candidate generation
}

def get_schema_top_k(schema: str, freq: int = 0) -> int:
    """Return risk-adjusted Top-K for non-engine callers (scripts, policy export).

    Person: ``freq`` 0–1 → 50, ``freq`` ≥ 2 → 200. ``EkycenseBaselineEngine`` uses
    separate inline limits (512 / 1024) for Person vector search, not this helper.
    """
    if schema in BLOCKED_SCHEMAS:
        raise ValueError(f"Schema '{schema}' is explicitly blocked from standard retrieval routing.")
    
    if schema == "Person":
        if freq == 0: return 50
        if freq == 1: return 50
        return 200 # freq >= 2
        
    return SCHEMA_TOP_K_DEFAULTS.get(schema, 100)

def validate_schema_routing(schema: str):
    """Raises ValueError if a schema is blocked or unsupported."""
    if not schema:
        raise ValueError("CRITICAL: Schema filtering is mandatory for safe candidate generation.")
    if schema in BLOCKED_SCHEMAS:
        raise ValueError(f"Schema '{schema}' is explicitly blocked from standard retrieval routing.")

def evaluate_chi_review_policy(script_type: str, candidate_script: str = "", confidence_score: float = 0.0) -> dict:
    """
    Decision Engine Policy: Evaluates script routing.
    If script_type or candidate_script contains CHI, flags the candidate for mandatory human review 
    unless transliteration mappings exist (which are not yet built).
    """
    if "CHI" in (script_type or "") or "CHI" in (candidate_script or ""):
        return {
            "status": "REQUIRES_REVIEW",
            "reason": "CHI scripts lack native transliteration mappings; autonomous match confidence is unreliable.",
            "auto_approve_eligible": False
        }
    return {
        "status": "STANDARD_ROUTING",
        "auto_approve_eligible": True
    }

def route_vessel_candidate(query_text: str) -> dict:
    """
    Reroutes strictly identifier-based Vessel representations to exact-match pipelines.
    Returns {"route": "identifier", "value": IMO_NUM} if matched,
    otherwise returns {"route": "semantic", "value": query_text}.
    """
    imo_pattern = r'^IMO[\s-]?(\d{7})$'
    match = re.match(imo_pattern, query_text.strip(), flags=re.IGNORECASE)
    if match:
        return {"route": "identifier", "value": f"IMO{match.group(1)}"}
    return {"route": "semantic", "value": query_text}
