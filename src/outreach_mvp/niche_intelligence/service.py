"""Transport-independent Niche Intelligence service boundary."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Protocol
import uuid

from pydantic import ValidationError

from outreach_mvp.config import load_config
from outreach_mvp.database.connection import connection_scope
from outreach_mvp.database.migrations import apply_migrations
from outreach_mvp.database.repositories import (
    CorruptDataError,
    NicheRunRecord,
    NicheRunStatus,
    ProjectRecord,
    create_niche_run,
    create_project,
    get_latest_niche_pack,
    get_niche_run,
    get_project,
)
from outreach_mvp.models.niche_pack import NicheKnowledgePack
from outreach_mvp.niche_intelligence.contract import (
    CompletedPackInconsistentError,
    CompletedPackMissingError,
    NicheIntelligenceRequest,
    NicheIntelligenceResult,
    NicheIntelligenceRun,
    NicheIntelligenceRunStatus,
    PersistenceIntegrityError,
    RunNotFoundError,
    normalize_service_names,
    utc_datetime,
)


class NicheIntelligenceService(Protocol):
    """Application operations for Niche Intelligence orchestration."""

    def start(self, request: NicheIntelligenceRequest) -> NicheIntelligenceRun:
        ...

    def get_run(self, run_id: str) -> NicheIntelligenceRun:
        ...

    def get_result(self, run_id: str) -> NicheIntelligenceResult:
        ...


class PersistedNicheIntelligenceService:
    """Persisted service boundary without intelligence generation."""

    def __init__(
        self,
        *,
        db_path: str | Path | None = None,
        id_generator: Callable[[], str] | None = None,
        clock: Callable[[], datetime] | None = None,
        schema_version: str = "0.1",
    ) -> None:
        self._db_path = Path(load_config().db_path if db_path is None else db_path)
        self._id_generator = id_generator or (lambda: str(uuid.uuid4()))
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._schema_version = schema_version

    def start(self, request: NicheIntelligenceRequest) -> NicheIntelligenceRun:
        request = NicheIntelligenceRequest.model_validate(request)
        timestamp = utc_datetime(self._clock())
        project_id = self._new_id()
        run_id = self._new_id()

        try:
            with self._connection() as connection:
                create_project(
                    connection,
                    project_id=project_id,
                    niche=request.niche,
                    geography=request.geography,
                    available_services=request.available_services,
                    campaign_constraints=request.campaign_constraints,
                    created_at=timestamp,
                    updated_at=timestamp,
                    commit=False,
                )
                run_record = create_niche_run(
                    connection,
                    run_id=run_id,
                    project_id=project_id,
                    status=NicheRunStatus.PENDING,
                    schema_version=self._schema_version,
                    started_at=timestamp,
                    commit=False,
                )
        except (sqlite3.Error, ValueError) as exc:
            raise PersistenceIntegrityError("Could not start niche intelligence run") from exc

        return _run_from_record(run_record)

    def get_run(self, run_id: str) -> NicheIntelligenceRun:
        try:
            with self._connection() as connection:
                run_record = get_niche_run(connection, run_id)
            if run_record is None:
                raise RunNotFoundError(f"Unknown niche intelligence run: {run_id}")
            return _run_from_record(run_record)
        except RunNotFoundError:
            raise
        except (sqlite3.Error, CorruptDataError, ValueError, ValidationError) as exc:
            raise PersistenceIntegrityError(
                f"Could not retrieve niche intelligence run: {run_id}"
            ) from exc

    def get_result(self, run_id: str) -> NicheIntelligenceResult:
        try:
            with self._connection() as connection:
                run_record = get_niche_run(connection, run_id)
                if run_record is None:
                    raise RunNotFoundError(f"Unknown niche intelligence run: {run_id}")

                run = _run_from_record(run_record)
                if run.status != NicheIntelligenceRunStatus.COMPLETED:
                    return NicheIntelligenceResult(run=run, pack=None)

                project = get_project(connection, run.project_id)
                if project is None:
                    raise PersistenceIntegrityError(
                        f"Run {run.run_id} references missing project {run.project_id}"
                    )
                pack = get_latest_niche_pack(connection, run.run_id)
        except RunNotFoundError:
            raise
        except PersistenceIntegrityError:
            raise
        except (sqlite3.Error, CorruptDataError, ValueError, ValidationError) as exc:
            raise PersistenceIntegrityError(
                f"Could not retrieve niche intelligence result: {run_id}"
            ) from exc

        if pack is None:
            raise CompletedPackMissingError(
                f"Completed run {run.run_id} has no persisted Niche Knowledge Pack"
            )

        _validate_pack_matches_project(pack, project)
        return NicheIntelligenceResult(run=run, pack=pack)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with connection_scope(self._db_path) as connection:
            apply_migrations(connection)
            yield connection

    def _new_id(self) -> str:
        value = self._id_generator()
        if not value or not value.strip():
            raise ValueError("id_generator returned an empty ID")
        return value


def _run_from_record(record: NicheRunRecord) -> NicheIntelligenceRun:
    return NicheIntelligenceRun(
        run_id=record.id,
        project_id=record.project_id,
        status=NicheIntelligenceRunStatus(record.status.value),
        started_at=record.started_at,
        completed_at=record.completed_at,
        error_message=record.error_message,
    )


def _validate_pack_matches_project(
    pack: NicheKnowledgePack,
    project: ProjectRecord,
) -> None:
    if pack.niche != project.niche:
        raise CompletedPackInconsistentError(
            "Completed pack niche does not match project request"
        )
    if pack.geography != project.geography:
        raise CompletedPackInconsistentError(
            "Completed pack geography does not match project request"
        )
    pack_services = normalize_service_names(pack.available_services)
    project_services = normalize_service_names(project.available_services)
    if pack_services != project_services:
        raise CompletedPackInconsistentError(
            "Completed pack available_services do not match project request"
        )
