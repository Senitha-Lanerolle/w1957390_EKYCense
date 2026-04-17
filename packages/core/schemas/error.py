"""Standardized error response schemas."""
from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    """Standardized API error response."""
    error_code: str = Field(..., description="Unique code for the error type (e.g. QDRANT_UNAVAILABLE)")
    message: str = Field(..., description="Human-readable error message")
    details: Optional[dict[str, Any]] = Field(None, description="Optional safe technical details for debugging")
    request_id: Optional[str] = Field(None, description="Optional trace/request ID for log correlation")
