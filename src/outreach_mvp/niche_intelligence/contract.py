"""Application contracts for the future Niche Intelligence Engine."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
import json
from typing import Annotated, Any, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field
from pydantic import StringConstraints, field_validator, model_validator

from outreach_mvp.models.niche_pack import NicheKnowledgePack


NonEmptyStr = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, pattern=r"\S"),
]


class NicheIntelligenceError(Exception):
    """Base application error for Niche Intelligence operations."""


class RunNotFoundError(NicheIntelligenceError):
    """Raised when a requested Niche Intelligence run does not exist."""


class PersistenceIntegrityError(NicheIntelligenceError):
    """Raised when persisted records violate application expectations."""


class CompletedPackMissingError(PersistenceIntegrityError):
    """Raised when a completed run has no persisted pack snapshot."""


class CompletedPackInconsistentError(PersistenceIntegrityError):
    """Raised when a completed pack contradicts its original project request."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NicheIntelligenceRequest(_StrictModel):
    """User input contract for starting future Niche Intelligence work."""

    niche: NonEmptyStr
    geography: NonEmptyStr
    available_services: list[NonEmptyStr] = Field(min_length=1)
    campaign_constraints: dict[str, Any] | None = None

    @field_validator("available_services")
    @classmethod
    def available_services_must_be_unique(cls, value: list[str]) -> list[str]:
        normalized = normalize_service_names(value)
        if len(set(normalized)) != len(normalized):
            raise ValueError("available_services must be unique after normalization")
        return value

    @field_validator("campaign_constraints")
    @classmethod
    def campaign_constraints_must_be_json_compatible(
        cls,
        value: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if value is None:
            return None
        try:
            json.dumps(value, allow_nan=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError("campaign_constraints must be JSON-compatible") from exc
        return value


class NicheIntelligenceRunStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class NicheIntelligenceRun(_StrictModel):
    """Execution state for a future Niche Intelligence run."""

    run_id: NonEmptyStr
    project_id: NonEmptyStr
    status: NicheIntelligenceRunStatus
    started_at: AwareDatetime
    completed_at: AwareDatetime | None = None
    error_message: NonEmptyStr | None = None

    @model_validator(mode="after")
    def validate_status_fields(self) -> Self:
        if self.status in {
            NicheIntelligenceRunStatus.PENDING,
            NicheIntelligenceRunStatus.RUNNING,
        }:
            if self.completed_at is not None:
                raise ValueError("pending/running runs must not include completed_at")
            if self.error_message is not None:
                raise ValueError("pending/running runs must not include error_message")

        if self.status == NicheIntelligenceRunStatus.COMPLETED:
            if self.completed_at is None:
                raise ValueError("completed run requires completed_at")
            if self.error_message is not None:
                raise ValueError("completed run must not include error_message")

        if self.status == NicheIntelligenceRunStatus.FAILED:
            if self.error_message is None:
                raise ValueError("failed run requires error_message")
            if self.completed_at is not None:
                raise ValueError("failed run must not include completed_at")

        return self


class NicheIntelligenceResult(_StrictModel):
    """Run state plus optional final Niche Knowledge Pack."""

    run: NicheIntelligenceRun
    pack: NicheKnowledgePack | None

    @model_validator(mode="after")
    def validate_pack_matches_status(self) -> Self:
        if self.run.status == NicheIntelligenceRunStatus.COMPLETED:
            if self.pack is None:
                raise ValueError("completed result requires pack")
        elif self.pack is not None:
            raise ValueError("non-completed result must not include pack")
        return self


def normalize_service_name(value: str) -> str:
    return " ".join(value.casefold().split())


def normalize_service_names(values: list[str]) -> tuple[str, ...]:
    return tuple(sorted(normalize_service_name(value) for value in values))


def utc_datetime(value: datetime) -> datetime:
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise ValueError("datetime must include timezone information")
    return value
