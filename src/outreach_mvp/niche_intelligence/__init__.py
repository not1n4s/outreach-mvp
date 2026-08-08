"""Niche Intelligence application boundary."""

from outreach_mvp.niche_intelligence.contract import (
    CompletedPackInconsistentError,
    CompletedPackMissingError,
    NicheIntelligenceError,
    NicheIntelligenceRequest,
    NicheIntelligenceResult,
    NicheIntelligenceRun,
    NicheIntelligenceRunStatus,
    PersistenceIntegrityError,
    RunNotFoundError,
)
from outreach_mvp.niche_intelligence.service import (
    NicheIntelligenceService,
    PersistedNicheIntelligenceService,
)

__all__ = [
    "CompletedPackInconsistentError",
    "CompletedPackMissingError",
    "NicheIntelligenceError",
    "NicheIntelligenceRequest",
    "NicheIntelligenceResult",
    "NicheIntelligenceRun",
    "NicheIntelligenceRunStatus",
    "NicheIntelligenceService",
    "PersistedNicheIntelligenceService",
    "PersistenceIntegrityError",
    "RunNotFoundError",
]
