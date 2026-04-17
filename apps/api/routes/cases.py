"""Cases route — GET /api/v1/cases, GET /api/v1/cases/stats, GET /api/v1/cases/{id}."""
from __future__ import annotations
from datetime import datetime
from fastapi import APIRouter, HTTPException
from sqlalchemy import select, func

from packages.data.db import db_session
from packages.data.models import CaseReview, VerificationCase
from packages.data.repositories.case_repo import get_case, list_cases
from packages.core.schemas.cases import CaseDetailOut, CaseOut, CaseStatsOut

router = APIRouter(tags=["cases"])


@router.get("/cases-stats", response_model=CaseStatsOut)
def api_get_case_stats():
    """Get aggregated metrics for the overview dashboard."""
    with db_session() as db:
        # 1. Total Screened
        total = db.query(func.count(VerificationCase.id)).scalar() or 0

        # 2. Open Reviews (OPEN, IN_REVIEW, REOPENED)
        open_reviews = db.query(func.count(CaseReview.case_id)).filter(
            CaseReview.status.in_(["OPEN", "IN_REVIEW", "REOPENED"])
        ).scalar() or 0

        # 3. High Risk / Matches
        high_risk = db.query(func.count(VerificationCase.id)).filter(
            VerificationCase.risk_level == "HIGH"
        ).scalar() or 0

        # 4. Resolved Today (Approximate by reviewed_at)
        today_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        resolved_today = db.query(func.count(CaseReview.case_id)).filter(
            CaseReview.status.in_(["CLEARED", "REJECTED"]),
            CaseReview.reviewed_at >= today_start
        ).scalar() or 0

        # 5. Outcome Mix
        outcomes = {
            "MATCH": db.query(func.count(VerificationCase.id)).filter(VerificationCase.decision == "MATCH").scalar() or 0,
            "PARTIAL_MATCH": db.query(func.count(VerificationCase.id)).filter(VerificationCase.decision == "PARTIAL_MATCH").scalar() or 0,
            "NO_MATCH": db.query(func.count(VerificationCase.id)).filter(VerificationCase.decision == "NO_MATCH").scalar() or 0,
        }

        return CaseStatsOut(
            total_cases=total,
            open_reviews=open_reviews,
            high_risk_matches=high_risk,
            resolved_today=resolved_today,
            outcome_distribution=outcomes
        )


@router.get("/cases", response_model=list[CaseOut])
def api_list_cases(limit: int = 50):
    """List all verification cases with review metadata."""
    limit = max(1, min(limit, 500))

    with db_session() as db:
        rows = list_cases(db, limit=limit)
        case_ids = [r.id for r in rows]
        review_map: dict[int, dict] = {}

        if case_ids:
            stmt = (
                select(
                    CaseReview.case_id, CaseReview.status, CaseReview.reviewed_by,
                    CaseReview.reviewed_at, CaseReview.final_decision, CaseReview.final_risk_level,
                )
                .where(CaseReview.case_id.in_(case_ids))
            )
            for cid, st, rb, ra, fd, frl in db.execute(stmt).all():
                review_map[int(cid)] = {
                    "review_status": str(st) if st else "OPEN",
                    "reviewed_by": rb, "reviewed_at": ra,
                    "final_decision": fd, "final_risk_level": frl,
                }

        return [
            CaseOut(
                id=r.id, full_name=r.full_name, country=r.country,
                decision=r.decision, risk_level=r.risk_level, created_at=r.created_at,
                **review_map.get(r.id, {"review_status": "OPEN"}),
            )
            for r in rows
        ]


@router.get("/cases/{case_id}", response_model=CaseDetailOut)
def api_get_case(case_id: int):
    """Get full case detail including request/response JSON."""
    with db_session() as db:
        r = get_case(db, case_id=case_id)
        if not r:
            raise HTTPException(status_code=404, detail="Case not found")

        review_row = db.query(CaseReview).filter(CaseReview.case_id == case_id).one_or_none()

        return CaseDetailOut(
            id=r.id, full_name=r.full_name, country=r.country,
            decision=r.decision, risk_level=r.risk_level, created_at=r.created_at,
            review_status=review_row.status if review_row else "OPEN",
            reviewed_by=review_row.reviewed_by if review_row else None,
            reviewed_at=review_row.reviewed_at if review_row else None,
            final_decision=review_row.final_decision if review_row else None,
            final_risk_level=review_row.final_risk_level if review_row else None,
            request_json=r.request_json,
            response_json=r.response_json,
        )
