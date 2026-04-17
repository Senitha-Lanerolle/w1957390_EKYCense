"""Review route — status transitions, final decisions, notes, timeline."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from sqlalchemy.exc import SQLAlchemyError

from packages.core.schemas.cases import CaseDetailOut
from packages.core.schemas.review import (
    AddNoteIn, AuditLogOut, CaseNoteOut, CaseReviewOut, CaseTimelineOut,
    FinalDecisionIn, SetStatusIn,
)
from packages.data.db import db_session
from packages.data.repositories.case_repo import get_case
from packages.data.repositories.review_repo import (
    add_note, get_or_create_review, list_audit_logs, list_notes, set_final_decision, set_status,
)

router = APIRouter(tags=["cases-review"])


def _to_review_out(obj: Any) -> CaseReviewOut:
    if hasattr(CaseReviewOut, "model_validate"):
        return CaseReviewOut.model_validate(obj, from_attributes=True)
    return CaseReviewOut.from_orm(obj)  # type: ignore[attr-defined]


def _to_note_out(obj: Any) -> CaseNoteOut:
    if hasattr(CaseNoteOut, "model_validate"):
        return CaseNoteOut.model_validate(obj, from_attributes=True)
    return CaseNoteOut.from_orm(obj)  # type: ignore[attr-defined]


def _to_audit_out(obj: Any) -> AuditLogOut:
    if hasattr(AuditLogOut, "model_validate"):
        return AuditLogOut.model_validate(obj, from_attributes=True)
    return AuditLogOut.from_orm(obj)  # type: ignore[attr-defined]


def _ensure_case_exists(db, case_id: int):
    c = get_case(db, case_id=case_id)
    if not c:
        raise HTTPException(status_code=404, detail="Case not found")
    return c


@router.get("/cases/{case_id}/review", response_model=CaseReviewOut)
def api_get_review(case_id: int):
    with db_session() as db:
        _ensure_case_exists(db, case_id)
        r = get_or_create_review(db, case_id)
        db.commit()
        db.refresh(r)
        return _to_review_out(r)


@router.patch("/cases/{case_id}/status", response_model=CaseReviewOut)
def api_set_status(case_id: int, payload: SetStatusIn):
    try:
        with db_session() as db:
            _ensure_case_exists(db, case_id)
            r = set_status(db, case_id, payload.status, reviewed_by=payload.reviewed_by)
            db.commit()
            db.refresh(r)
            return _to_review_out(r)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except SQLAlchemyError as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/cases/{case_id}/final-decision", response_model=CaseReviewOut)
def api_set_final_decision(case_id: int, payload: FinalDecisionIn):
    try:
        with db_session() as db:
            _ensure_case_exists(db, case_id)
            r = set_final_decision(
                db, case_id,
                payload.final_decision, payload.final_risk_level,
                reason=payload.reason, reviewed_by=payload.reviewed_by,
            )
            db.commit()
            db.refresh(r)
            return _to_review_out(r)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except SQLAlchemyError as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/cases/{case_id}/notes", response_model=list[CaseNoteOut])
def api_list_notes(case_id: int, limit: int = 50):
    with db_session() as db:
        _ensure_case_exists(db, case_id)
        return [_to_note_out(n) for n in list_notes(db, case_id, limit=limit)]


@router.post("/cases/{case_id}/notes", response_model=CaseNoteOut)
def api_add_note(case_id: int, payload: AddNoteIn):
    with db_session() as db:
        _ensure_case_exists(db, case_id)
        n = add_note(db, case_id, payload.note, author=payload.author)
        db.commit()
        db.refresh(n)
        return _to_note_out(n)


@router.get("/cases/{case_id}/timeline", response_model=CaseTimelineOut)
def api_case_timeline(case_id: int, limit: int = 50):
    """Full timeline: case detail + review + notes + audit logs."""
    limit = max(1, min(limit, 200))
    with db_session() as db:
        c = _ensure_case_exists(db, case_id)
        r = get_or_create_review(db, case_id)
        db.commit()
        db.refresh(r)
        
        notes = list_notes(db, case_id, limit=limit)
        audit_logs = list_audit_logs(db, case_id, limit=limit)

        case_out = CaseDetailOut(
            id=c.id, full_name=c.full_name, country=c.country,
            decision=c.decision, risk_level=c.risk_level, created_at=c.created_at,
            review_status=r.status, reviewed_by=r.reviewed_by,
            reviewed_at=r.reviewed_at, final_decision=r.final_decision,
            final_risk_level=r.final_risk_level,
            request_json=c.request_json, response_json=c.response_json,
        )

        return CaseTimelineOut(
            case=case_out,
            review=_to_review_out(r),
            notes=[_to_note_out(n) for n in notes],
            audit_logs=[_to_audit_out(a) for a in audit_logs],
        )
