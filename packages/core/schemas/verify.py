from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field
from packages.core.constants import Decision, RISK_LEVELS


class VerifyRequest(BaseModel):
    """Incoming verification request."""

    full_name: str = Field(..., min_length=2, max_length=120)
    country: Optional[str] = None
    top_k: int = Field(5, ge=1, le=50)


class CandidateHit(BaseModel):
    """A single candidate match returned by the pipeline."""

    person_id: str
    matched_name: str
    dataset: Optional[str] = None
    lexical_similarity: float
    semantic_similarity: float
    fuzzy_score: float
    decision: Decision
    # Extended Traceability Metadata (Optional)
    is_alias: Optional[bool] = Field(None, description="Whether the hit came from an alias record")
    alias_type: Optional[str] = Field(None, description="The type of alias (e.g. token_sort, subset_fl)")
    primary_name: Optional[str] = Field(None, description="The true primary name for this entity")
    collection_source: Optional[str] = Field(None, description="Which Qdrant collection this hit was sourced from")


class VerifyResponse(BaseModel):
    """Full verification response."""

    query: Dict[str, Any]
    decision: Decision
    risk_level: RISK_LEVELS
    top_hits: List[CandidateHit]
    explanation: Dict[str, Any]
    case_id: Optional[int] = Field(
        default=None,
        description="Primary key of the persisted verification_cases row when audit logging succeeded.",
    )
    matches: List[CandidateHit] = Field(
        default_factory=list,
        deprecated=True,
        description="Deprecated: mirrors top_hits for backward compatibility. Prefer top_hits.",
    )
