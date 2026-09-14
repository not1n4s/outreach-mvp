"""Explicit SQLite repositories for Phase 1 persistence."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
import json
import sqlite3
from typing import Any

from pydantic import ValidationError

from outreach_mvp.models.evidence import (
    EvidenceRecord,
    EvidenceRecordAdapter,
    validate_evidence_record,
)
from outreach_mvp.models.niche_pack import NicheKnowledgePack


class NotFoundError(LookupError):
    """Raised when an expected persisted record does not exist."""


class CorruptDataError(ValueError):
    """Raised when persisted JSON no longer satisfies domain contracts."""


class NicheRunStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True)
class ProjectRecord:
    id: str
    niche: str
    geography: str
    available_services: list[str]
    campaign_constraints: Any | None
    created_at: datetime
    updated_at: datetime

    def __post_init__(self) -> None:
        _require_non_empty(self.id, "project id")
        _require_non_empty(self.niche, "project niche")
        _require_non_empty(self.geography, "project geography")
        if not self.available_services:
            raise ValueError("project available_services must not be empty")
        for service in self.available_services:
            _require_non_empty(service, "project available service")
        _require_timezone_aware(self.created_at, "project created_at")
        _require_timezone_aware(self.updated_at, "project updated_at")


@dataclass(frozen=True)
class NicheRunRecord:
    id: str
    project_id: str
    status: NicheRunStatus
    started_at: datetime
    completed_at: datetime | None
    schema_version: str
    error_message: str | None

    def __post_init__(self) -> None:
        _require_non_empty(self.id, "niche run id")
        _require_non_empty(self.project_id, "niche run project_id")
        _require_non_empty(self.schema_version, "niche run schema_version")
        _require_timezone_aware(self.started_at, "niche run started_at")
        if self.completed_at is not None:
            _require_timezone_aware(self.completed_at, "niche run completed_at")
        if self.status == NicheRunStatus.COMPLETED and self.completed_at is None:
            raise ValueError("completed niche run requires completed_at")


def create_project(
    connection: sqlite3.Connection,
    *,
    project_id: str,
    niche: str,
    geography: str,
    available_services: list[str],
    campaign_constraints: Any | None = None,
    created_at: datetime | None = None,
    updated_at: datetime | None = None,
    commit: bool = True,
) -> ProjectRecord:
    now = _utc_now()
    record = ProjectRecord(
        id=project_id,
        niche=niche,
        geography=geography,
        available_services=available_services,
        campaign_constraints=campaign_constraints,
        created_at=created_at or now,
        updated_at=updated_at or created_at or now,
    )
    connection.execute(
        """
        INSERT INTO projects (
            id,
            niche,
            geography,
            available_services_json,
            campaign_constraints_json,
            created_at,
            updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record.id,
            record.niche,
            record.geography,
            _json_dumps(record.available_services),
            _json_dumps(record.campaign_constraints)
            if record.campaign_constraints is not None
            else None,
            _datetime_to_text(record.created_at),
            _datetime_to_text(record.updated_at),
        ),
    )
    if commit:
        connection.commit()
    return record


def get_project(
    connection: sqlite3.Connection,
    project_id: str,
) -> ProjectRecord | None:
    row = connection.execute(
        """
        SELECT
            id,
            niche,
            geography,
            available_services_json,
            campaign_constraints_json,
            created_at,
            updated_at
        FROM projects
        WHERE id = ?
        """,
        (project_id,),
    ).fetchone()
    if row is None:
        return None
    return _project_from_row(row)


def create_niche_run(
    connection: sqlite3.Connection,
    *,
    run_id: str,
    project_id: str,
    schema_version: str,
    status: NicheRunStatus | str = NicheRunStatus.PENDING,
    started_at: datetime | None = None,
    completed_at: datetime | None = None,
    error_message: str | None = None,
    commit: bool = True,
) -> NicheRunRecord:
    record = NicheRunRecord(
        id=run_id,
        project_id=project_id,
        status=NicheRunStatus(status),
        started_at=started_at or _utc_now(),
        completed_at=completed_at,
        schema_version=schema_version,
        error_message=error_message,
    )
    connection.execute(
        """
        INSERT INTO niche_runs (
            id,
            project_id,
            status,
            started_at,
            completed_at,
            schema_version,
            error_message
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record.id,
            record.project_id,
            record.status.value,
            _datetime_to_text(record.started_at),
            _datetime_to_text(record.completed_at) if record.completed_at else None,
            record.schema_version,
            record.error_message,
        ),
    )
    if commit:
        connection.commit()
    return record


def get_niche_run(
    connection: sqlite3.Connection,
    run_id: str,
) -> NicheRunRecord | None:
    row = connection.execute(
        """
        SELECT
            id,
            project_id,
            status,
            started_at,
            completed_at,
            schema_version,
            error_message
        FROM niche_runs
        WHERE id = ?
        """,
        (run_id,),
    ).fetchone()
    if row is None:
        return None
    return _niche_run_from_row(row)


def update_niche_run_status(
    connection: sqlite3.Connection,
    *,
    run_id: str,
    status: NicheRunStatus | str,
    completed_at: datetime | None = None,
    error_message: str | None = None,
    commit: bool = True,
) -> NicheRunRecord:
    current = get_niche_run(connection, run_id)
    if current is None:
        raise NotFoundError(f"Unknown niche run: {run_id}")

    new_status = NicheRunStatus(status)
    if new_status == NicheRunStatus.COMPLETED and completed_at is None:
        raise ValueError("completed niche run requires completed_at")
    if completed_at is not None:
        _require_timezone_aware(completed_at, "niche run completed_at")

    connection.execute(
        """
        UPDATE niche_runs
        SET status = ?, completed_at = ?, error_message = ?
        WHERE id = ?
        """,
        (
            new_status.value,
            _datetime_to_text(completed_at) if completed_at else None,
            error_message,
            run_id,
        ),
    )
    if commit:
        connection.commit()
    updated = get_niche_run(connection, run_id)
    if updated is None:
        raise NotFoundError(f"Unknown niche run after update: {run_id}")
    return updated


def save_evidence(
    connection: sqlite3.Connection,
    *,
    run_id: str,
    evidence_record: EvidenceRecord,
    created_at: datetime | None = None,
    commit: bool = True,
) -> None:
    validated = validate_evidence_record(evidence_record)
    timestamp = created_at or _utc_now()
    _require_timezone_aware(timestamp, "evidence created_at")
    connection.execute(
        """
        INSERT INTO evidence_records (
            id,
            run_id,
            classification,
            record_json,
            created_at
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            validated.id,
            run_id,
            validated.classification.value,
            EvidenceRecordAdapter.dump_json(validated).decode("utf-8"),
            _datetime_to_text(timestamp),
        ),
    )
    if commit:
        connection.commit()


def list_evidence(
    connection: sqlite3.Connection,
    run_id: str,
) -> list[EvidenceRecord]:
    rows = connection.execute(
        """
        SELECT record_json
        FROM evidence_records
        WHERE run_id = ?
        ORDER BY created_at, id
        """,
        (run_id,),
    ).fetchall()
    return [_evidence_from_json(row["record_json"]) for row in rows]


def save_niche_pack(
    connection: sqlite3.Connection,
    *,
    run_id: str,
    niche_pack: NicheKnowledgePack,
    created_at: datetime | None = None,
    commit: bool = True,
) -> int:
    validated = NicheKnowledgePack.model_validate(niche_pack)
    timestamp = created_at or _utc_now()
    _require_timezone_aware(timestamp, "niche pack created_at")
    cursor = connection.execute(
        """
        INSERT INTO niche_packs (
            run_id,
            schema_version,
            pack_json,
            created_at
        )
        VALUES (?, ?, ?, ?)
        """,
        (
            run_id,
            validated.schema_version,
            validated.model_dump_json(),
            _datetime_to_text(timestamp),
        ),
    )
    if commit:
        connection.commit()
    return int(cursor.lastrowid)


def get_latest_niche_pack(
    connection: sqlite3.Connection,
    run_id: str,
) -> NicheKnowledgePack | None:
    row = connection.execute(
        """
        SELECT pack_json
        FROM niche_packs
        WHERE run_id = ?
        ORDER BY id DESC
        LIMIT 1
        """,
        (run_id,),
    ).fetchone()
    if row is None:
        return None
    return _niche_pack_from_json(row["pack_json"])


def _project_from_row(row: sqlite3.Row) -> ProjectRecord:
    try:
        available_services = json.loads(row["available_services_json"])
        campaign_constraints = (
            json.loads(row["campaign_constraints_json"])
            if row["campaign_constraints_json"] is not None
            else None
        )
    except json.JSONDecodeError as exc:
        raise CorruptDataError("Corrupt project JSON") from exc

    return ProjectRecord(
        id=row["id"],
        niche=row["niche"],
        geography=row["geography"],
        available_services=available_services,
        campaign_constraints=campaign_constraints,
        created_at=_datetime_from_text(row["created_at"], "project created_at"),
        updated_at=_datetime_from_text(row["updated_at"], "project updated_at"),
    )


def _niche_run_from_row(row: sqlite3.Row) -> NicheRunRecord:
    return NicheRunRecord(
        id=row["id"],
        project_id=row["project_id"],
        status=NicheRunStatus(row["status"]),
        started_at=_datetime_from_text(row["started_at"], "niche run started_at"),
        completed_at=_datetime_from_text(row["completed_at"], "niche run completed_at")
        if row["completed_at"] is not None
        else None,
        schema_version=row["schema_version"],
        error_message=row["error_message"],
    )


def _evidence_from_json(value: str) -> EvidenceRecord:
    try:
        return validate_evidence_record(json.loads(value))
    except (json.JSONDecodeError, ValidationError, ValueError) as exc:
        raise CorruptDataError("Corrupt evidence record JSON") from exc


def _niche_pack_from_json(value: str) -> NicheKnowledgePack:
    try:
        return NicheKnowledgePack.model_validate_json(value)
    except (ValidationError, ValueError) as exc:
        raise CorruptDataError("Corrupt niche pack JSON") from exc


def _json_dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _datetime_to_text(value: datetime) -> str:
    _require_timezone_aware(value, "datetime")
    return value.isoformat()


def _datetime_from_text(value: str, label: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    _require_timezone_aware(parsed, label)
    return parsed


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _require_non_empty(value: str, label: str) -> None:
    if not value or not value.strip():
        raise ValueError(f"{label} must not be empty")


def _require_timezone_aware(value: datetime, label: str) -> None:
    if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
        raise ValueError(f"{label} must include timezone information")
