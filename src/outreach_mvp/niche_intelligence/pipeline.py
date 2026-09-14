"""Phase 1 Niche Intelligence pipeline orchestration."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Protocol

from pydantic import ValidationError

from outreach_mvp.database.connection import connection_scope
from outreach_mvp.database.migrations import apply_migrations
from outreach_mvp.database.repositories import (
    CorruptDataError,
    NicheRunStatus,
    NotFoundError,
    ProjectRecord,
    get_latest_niche_pack,
    get_niche_run,
    get_project,
    save_evidence,
    save_niche_pack,
    update_niche_run_status,
)
from outreach_mvp.intelligence.knowledge_pack_synthesis import (
    KnowledgePackSynthesisError,
    KnowledgePackSynthesisIntegrityError,
    KnowledgePackSynthesisResult,
    KnowledgePackSynthesisStatus,
    KnowledgePackSynthesizer,
)
from outreach_mvp.intelligence.research_plan import ResearchPlanner
from outreach_mvp.intelligence.research_plan_execution import (
    ResearchPlanExecutionError,
    ResearchPlanExecutionIntegrityError,
    ResearchPlanExecutionResult,
    ResearchPlanExecutor,
)
from outreach_mvp.intelligence.research_plan_relevance import (
    ResearchPlanRelevanceAnalyzer,
    ResearchPlanRelevanceError,
    ResearchPlanRelevanceIntegrityError,
)
from outreach_mvp.models.evidence import FactEvidenceRecord
from outreach_mvp.models.niche_pack import NicheKnowledgePack
from outreach_mvp.niche_intelligence.contract import (
    NicheIntelligenceRequest,
    NicheIntelligenceResult,
    NicheIntelligenceRun,
    NicheIntelligenceRunStatus,
    PersistenceIntegrityError,
    RunNotFoundError,
    normalize_service_names,
    utc_datetime,
)


FAILED_SYNTHESIS_STATUSES = {
    KnowledgePackSynthesisStatus.INCOMPLETE_RESEARCH,
    KnowledgePackSynthesisStatus.INSUFFICIENT_EVIDENCE,
    KnowledgePackSynthesisStatus.SYNTHESIS_FAILED,
}


class NicheIntelligencePipelineError(Exception):
    """Base error for Phase 1 pipeline execution."""


class NicheIntelligencePipelineLifecycleError(NicheIntelligencePipelineError):
    """Raised when a run cannot be executed from its current lifecycle state."""


class NicheIntelligencePipelineIntegrityError(NicheIntelligencePipelineError):
    """Raised when pipeline contracts or persisted state violate invariants."""


class NicheIntelligencePipelineExecutionError(NicheIntelligencePipelineError):
    """Raised when an expected pipeline stage fails after execution starts."""


class NicheIntelligencePipeline(Protocol):
    """Executable Phase 1 Niche Intelligence boundary."""

    def execute(self, run_id: str) -> NicheIntelligenceResult:
        ...


class NicheIntelligencePipelineStore(Protocol):
    """Persistence port used by pipeline orchestration."""

    def load_request_for_run(self, run_id: str) -> tuple[NicheIntelligenceRun, NicheIntelligenceRequest]:
        ...

    def mark_running(self, run_id: str) -> NicheIntelligenceRun:
        ...

    def mark_failed(self, run_id: str, message: str) -> NicheIntelligenceRun:
        ...

    def persist_success(
        self,
        *,
        run_id: str,
        facts: Sequence[FactEvidenceRecord],
        pack: NicheKnowledgePack,
        completed_at: datetime,
    ) -> NicheIntelligenceRun:
        ...

    def get_result(self, run_id: str) -> NicheIntelligenceResult:
        ...


class SequentialNicheIntelligencePipeline:
    """Sequential synchronous Phase 1 pipeline using injected components."""

    def __init__(
        self,
        *,
        store: NicheIntelligencePipelineStore,
        planner: ResearchPlanner,
        plan_executor: ResearchPlanExecutor,
        relevance_analyzer: ResearchPlanRelevanceAnalyzer,
        synthesizer: KnowledgePackSynthesizer,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._store = store
        self._planner = planner
        self._plan_executor = plan_executor
        self._relevance_analyzer = relevance_analyzer
        self._synthesizer = synthesizer
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def execute(self, run_id: str) -> NicheIntelligenceResult:
        run, request = self._store.load_request_for_run(run_id)
        if run.status is NicheIntelligenceRunStatus.RUNNING:
            raise NicheIntelligencePipelineLifecycleError("Niche Intelligence run is already executing")
        if run.status is NicheIntelligenceRunStatus.COMPLETED:
            return self._store.get_result(run_id)
        if run.status is NicheIntelligenceRunStatus.FAILED:
            raise NicheIntelligencePipelineLifecycleError("Failed Niche Intelligence runs are not rerun")
        if run.status is not NicheIntelligenceRunStatus.PENDING:
            raise NicheIntelligencePipelineLifecycleError("Niche Intelligence run is not executable")

        self._store.mark_running(run_id)
        try:
            plan = self._planner.plan(request)
            execution = self._plan_executor.execute(plan)
            relevance = self._relevance_analyzer.analyze(plan, execution)
            synthesis = self._synthesizer.synthesize(plan, relevance)
            return self._handle_synthesis_result(
                run_id=run_id,
                execution=execution,
                synthesis=synthesis,
            )
        except (ResearchPlanExecutionIntegrityError, ResearchPlanRelevanceIntegrityError, KnowledgePackSynthesisIntegrityError) as exc:
            self._mark_failed_after_started(run_id, "Pipeline integrity failure.")
            raise NicheIntelligencePipelineIntegrityError("Pipeline integrity failure.") from exc
        except (ResearchPlanExecutionError, ResearchPlanRelevanceError, KnowledgePackSynthesisError) as exc:
            self._mark_failed_after_started(run_id, "Pipeline execution failed.")
            raise NicheIntelligencePipelineExecutionError("Pipeline execution failed.") from exc
        except (PersistenceIntegrityError, ValidationError) as exc:
            self._mark_failed_after_started(run_id, "Pipeline persistence integrity failure.")
            raise NicheIntelligencePipelineIntegrityError("Pipeline persistence integrity failure.") from exc

    def _handle_synthesis_result(
        self,
        *,
        run_id: str,
        execution: ResearchPlanExecutionResult,
        synthesis: KnowledgePackSynthesisResult,
    ) -> NicheIntelligenceResult:
        if synthesis.status is KnowledgePackSynthesisStatus.COMPLETE:
            if synthesis.pack is None:
                self._mark_failed_after_started(run_id, "Knowledge Pack synthesis returned no pack.")
                raise NicheIntelligencePipelineIntegrityError("Complete synthesis requires a pack.")
            try:
                completed_at = utc_datetime(self._clock())
            except ValueError as exc:
                self._mark_failed_after_started(run_id, "Pipeline clock returned an invalid timestamp.")
                raise NicheIntelligencePipelineIntegrityError("Pipeline clock returned an invalid timestamp.") from exc
            try:
                completed = self._store.persist_success(
                    run_id=run_id,
                    facts=list(execution.facts),
                    pack=synthesis.pack,
                    completed_at=completed_at,
                )
            except PersistenceIntegrityError as exc:
                self._mark_failed_after_started(run_id, "Pipeline persistence integrity failure.")
                raise NicheIntelligencePipelineExecutionError("Could not persist completed Niche Intelligence run.") from exc
            return self._store.get_result(run_id)

        if synthesis.status in FAILED_SYNTHESIS_STATUSES:
            failed = self._store.mark_failed(run_id, _synthesis_failure_message(synthesis))
            return NicheIntelligenceResult(run=failed, pack=None)

        self._mark_failed_after_started(run_id, "Unexpected Knowledge Pack synthesis status.")
        raise NicheIntelligencePipelineIntegrityError("Unexpected Knowledge Pack synthesis status.")

    def _mark_failed_after_started(self, run_id: str, message: str) -> None:
        try:
            self._store.mark_failed(run_id, message)
        except (RunNotFoundError, PersistenceIntegrityError, NicheIntelligencePipelineError) as exc:
            raise NicheIntelligencePipelineExecutionError("Could not mark failed Niche Intelligence run.") from exc


class SqliteNicheIntelligencePipelineStore:
    """SQLite-backed pipeline persistence adapter."""

    def __init__(self, *, db_path: str | Path) -> None:
        self._db_path = Path(db_path)

    def load_request_for_run(self, run_id: str) -> tuple[NicheIntelligenceRun, NicheIntelligenceRequest]:
        try:
            with self._connection() as connection:
                run_record = get_niche_run(connection, run_id)
                if run_record is None:
                    raise RunNotFoundError(f"Unknown niche intelligence run: {run_id}")
                project = get_project(connection, run_record.project_id)
                if project is None:
                    raise PersistenceIntegrityError("Niche Intelligence run references a missing project")
        except RunNotFoundError:
            raise
        except PersistenceIntegrityError:
            raise
        except (sqlite3.Error, CorruptDataError, ValueError, ValidationError) as exc:
            raise PersistenceIntegrityError("Could not load Niche Intelligence run request") from exc

        return (
            _run_from_record(run_record),
            NicheIntelligenceRequest(
                niche=project.niche,
                geography=project.geography,
                available_services=project.available_services,
                campaign_constraints=project.campaign_constraints,
            ),
        )

    def mark_running(self, run_id: str) -> NicheIntelligenceRun:
        try:
            with self._connection() as connection:
                cursor = connection.execute(
                    "UPDATE niche_runs SET status = 'running' WHERE id = ? AND status = 'pending'",
                    (run_id,),
                )
                if cursor.rowcount != 1:
                    if get_niche_run(connection, run_id) is None:
                        raise RunNotFoundError("Unknown niche intelligence run")
                    raise NicheIntelligencePipelineLifecycleError("Run has already been claimed")
                return _run_from_record(get_niche_run(connection, run_id))
        except (sqlite3.Error, CorruptDataError, ValueError) as exc:
            raise PersistenceIntegrityError("Could not claim Niche Intelligence run") from exc

    def mark_failed(self, run_id: str, message: str) -> NicheIntelligenceRun:
        return self._update_status(
            run_id,
            status=NicheRunStatus.FAILED,
            error_message=_safe_status_message(message),
        )

    def persist_success(
        self,
        *,
        run_id: str,
        facts: Sequence[FactEvidenceRecord],
        pack: NicheKnowledgePack,
        completed_at: datetime,
    ) -> NicheIntelligenceRun:
        validated_facts = _dedupe_fact_evidence(facts)
        validated_pack = NicheKnowledgePack.model_validate(pack.model_dump(mode="json"))
        _validate_pack_evidence_subset(validated_pack, validated_facts)
        completed_at = utc_datetime(completed_at)

        try:
            with self._connection() as connection:
                run_record = get_niche_run(connection, run_id)
                if run_record is None:
                    raise RunNotFoundError(f"Unknown niche intelligence run: {run_id}")
                project = get_project(connection, run_record.project_id)
                if project is None:
                    raise PersistenceIntegrityError("Niche Intelligence run references a missing project")
                _validate_pack_matches_project(validated_pack, project)
                for fact in validated_facts:
                    save_evidence(
                        connection,
                        run_id=run_id,
                        evidence_record=fact,
                        created_at=completed_at,
                        commit=False,
                    )
                save_niche_pack(
                    connection,
                    run_id=run_id,
                    niche_pack=validated_pack,
                    created_at=completed_at,
                    commit=False,
                )
                run_record = update_niche_run_status(
                    connection,
                    run_id=run_id,
                    status=NicheRunStatus.COMPLETED,
                    completed_at=completed_at,
                    commit=False,
                )
        except (sqlite3.Error, NotFoundError, CorruptDataError, ValueError, ValidationError) as exc:
            raise PersistenceIntegrityError("Could not persist completed Niche Intelligence run") from exc
        return _run_from_record(run_record)

    def get_result(self, run_id: str) -> NicheIntelligenceResult:
        try:
            with self._connection() as connection:
                run_record = get_niche_run(connection, run_id)
                if run_record is None:
                    raise RunNotFoundError(f"Unknown niche intelligence run: {run_id}")
                project = get_project(connection, run_record.project_id)
                if project is None:
                    raise PersistenceIntegrityError("Niche Intelligence run references a missing project")
                run = _run_from_record(run_record)
                if run.status is not NicheIntelligenceRunStatus.COMPLETED:
                    return NicheIntelligenceResult(run=run, pack=None)
                pack = get_latest_niche_pack(connection, run_id)
        except RunNotFoundError:
            raise
        except (sqlite3.Error, CorruptDataError, ValueError, ValidationError) as exc:
            raise PersistenceIntegrityError("Could not retrieve Niche Intelligence pipeline result") from exc
        if pack is None:
            raise PersistenceIntegrityError("Completed run has no persisted Niche Knowledge Pack")
        _validate_pack_matches_project(pack, project)
        return NicheIntelligenceResult(run=run, pack=pack)

    def _update_status(
        self,
        run_id: str,
        *,
        status: NicheRunStatus,
        completed_at: datetime | None = None,
        error_message: str | None = None,
    ) -> NicheIntelligenceRun:
        try:
            with self._connection() as connection:
                record = update_niche_run_status(
                    connection,
                    run_id=run_id,
                    status=status,
                    completed_at=completed_at,
                    error_message=error_message,
                )
        except NotFoundError as exc:
            raise RunNotFoundError(f"Unknown niche intelligence run: {run_id}") from exc
        except (sqlite3.Error, CorruptDataError, ValueError, ValidationError) as exc:
            raise PersistenceIntegrityError("Could not update Niche Intelligence run status") from exc
        return _run_from_record(record)

    @contextmanager
    def _connection(self):
        with connection_scope(self._db_path) as connection:
            apply_migrations(connection)
            yield connection


def _run_from_record(record) -> NicheIntelligenceRun:
    return NicheIntelligenceRun(
        run_id=record.id,
        project_id=record.project_id,
        status=NicheIntelligenceRunStatus(record.status.value),
        started_at=record.started_at,
        completed_at=record.completed_at,
        error_message=record.error_message,
    )


def _dedupe_fact_evidence(facts: Iterable[FactEvidenceRecord]) -> list[FactEvidenceRecord]:
    deduped: list[FactEvidenceRecord] = []
    by_id: dict[str, FactEvidenceRecord] = {}
    for fact in facts:
        if not isinstance(fact, FactEvidenceRecord):
            raise PersistenceIntegrityError("Phase 1 pipeline persists only canonical FACT evidence")
        fact = FactEvidenceRecord.model_validate(fact.model_dump(mode="json"))
        existing = by_id.get(fact.id)
        if existing is not None:
            if existing.model_dump(mode="json") != fact.model_dump(mode="json"):
                raise PersistenceIntegrityError("Duplicate evidence IDs must have identical payloads")
            continue
        by_id[fact.id] = fact
        deduped.append(fact)
    return deduped


def _validate_pack_evidence_subset(
    pack: NicheKnowledgePack,
    facts: Sequence[FactEvidenceRecord],
) -> None:
    fact_ids = {fact.id for fact in facts}
    pack_source_ids = {record.id for record in pack.source_evidence}
    if not pack_source_ids.issubset(fact_ids):
        raise PersistenceIntegrityError("Pack source evidence must be a subset of persisted canonical evidence")
    by_id = {fact.id: fact.model_dump(mode="json") for fact in facts}
    if any(not isinstance(record, FactEvidenceRecord) or
           record.model_dump(mode="json") != by_id[record.id] for record in pack.source_evidence):
        raise PersistenceIntegrityError("Pack evidence must match canonical FACT payloads")


def _validate_pack_matches_project(pack: NicheKnowledgePack, project: ProjectRecord) -> None:
    if pack.niche != project.niche:
        raise PersistenceIntegrityError("Completed pack niche does not match project request")
    if pack.geography != project.geography:
        raise PersistenceIntegrityError("Completed pack geography does not match project request")
    if normalize_service_names(pack.available_services) != normalize_service_names(project.available_services):
        raise PersistenceIntegrityError("Completed pack available_services do not match project request")


def _synthesis_failure_message(synthesis: KnowledgePackSynthesisResult) -> str:
    if synthesis.status is KnowledgePackSynthesisStatus.INCOMPLETE_RESEARCH:
        return "Niche Intelligence research was incomplete."
    if synthesis.status is KnowledgePackSynthesisStatus.INSUFFICIENT_EVIDENCE:
        return "Niche Intelligence found insufficient evidence for a Knowledge Pack."
    if synthesis.status is KnowledgePackSynthesisStatus.SYNTHESIS_FAILED:
        return "Niche Intelligence synthesis failed."
    return "Niche Intelligence pipeline failed."


def _safe_status_message(message: str) -> str:
    normalized = " ".join(message.split())
    if not normalized:
        return "Niche Intelligence pipeline failed."
    return normalized[:500]
