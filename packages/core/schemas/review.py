"""Pydantic schemas for the review workflow."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field

from packages.core.schemas.cases import CaseDetailOut


class SetStatusIn(BaseModel):
    """Payload to change review status."""

    status: str
    reviewed_by: Optional[str] = None


class FinalDecisionIn(BaseModel):
    """Payload to record the analyst's final decision."""

    final_decision: str
    final_risk_level: str
    reason: Optional[str] = None
    reviewed_by: Optional[str] = None


class AddNoteIn(BaseModel):
    """Payload to add a note to a case."""

    note: str
    author: Optional[str] = None


class CaseReviewOut(BaseModel):
    """Serialised review state."""

    case_id: int
    status: str
    final_decision: Optional[str] = None
    final_risk_level: Optional[str] = None
    reason: Optional[str] = None
    reviewed_by: Optional[str] = None
    reviewed_at: Optional[datetime] = None
    updated_at: datetime


class CaseNoteOut(BaseModel):
    """Serialised note."""

    id: int
    case_id: int
    note: str
    author: Optional[str] = None
    created_at: datetime


class AuditLogOut(BaseModel):
    """Serialised audit log."""

    id: int
    case_id: int
    timestamp: datetime
    actor: Optional[str] = None
    action: str
    previous_value: Optional[dict] = None
    new_value: Optional[dict] = None
    justification: Optional[str] = None


class CaseTimelineOut(BaseModel):
    """Full timeline: case + review + notes + audit logs."""

    case: CaseDetailOut
    review: Optional[CaseReviewOut] = None
    notes: list[CaseNoteOut] = Field(default_factory=list)
    audit_logs: list[AuditLogOut] = Field(default_factory=list)
