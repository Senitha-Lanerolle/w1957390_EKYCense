from datetime import datetime
from typing import Literal, Optional
from pydantic import BaseModel
from packages.core.constants import Decision, RISK_LEVELS, ReviewStatus


class CaseOut(BaseModel):
    """Summary view of a verification case."""

    id: int
    full_name: str
    country: Optional[str] = None
    decision: Decision
    risk_level: RISK_LEVELS
    created_at: datetime

    review_status: ReviewStatus
    reviewed_by: Optional[str] = None
    reviewed_at: Optional[datetime] = None
    final_decision: Optional[Decision] = None
    final_risk_level: Optional[RISK_LEVELS] = None


class CaseDetailOut(CaseOut):
    """Full detail view including raw request/response JSON."""

    request_json: dict
    response_json: dict


class CaseStatsOut(BaseModel):
    """Aggregated stats for the analyst dashboard."""

    total_cases: int
    open_reviews: int
    high_risk_matches: int
    resolved_today: int
    outcome_distribution: dict[str, int]
