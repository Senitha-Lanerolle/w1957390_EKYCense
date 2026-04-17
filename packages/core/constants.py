"""Core application constants and vocabularies."""
from typing import Literal

# Canonical Decisions
Decision = Literal["MATCH", "PARTIAL_MATCH", "NO_MATCH"]
RISK_LEVELS = Literal["HIGH", "MEDIUM", "LOW"]

# Review Statuses
ReviewStatus = Literal["OPEN", "IN_REVIEW", "CLEARED", "REJECTED"]

# Type aliases for reuse
DecisionMatch = Literal["MATCH"]
DecisionPartial = Literal["PARTIAL_MATCH"]
DecisionNoMatch = Literal["NO_MATCH"]

RiskHigh = Literal["HIGH"]
RiskMedium = Literal["MEDIUM"]
RiskLow = Literal["LOW"]
