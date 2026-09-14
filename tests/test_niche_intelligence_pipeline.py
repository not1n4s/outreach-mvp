from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import pytest

from outreach_mvp.database.connection import connection_scope
from outreach_mvp.database.migrations import apply_migrations
from outreach_mvp.database.repositories import (
    NicheRunStatus,
    create_niche_run,
    create_project,
    get_latest_niche_pack,
    get_niche_run,
    list_evidence,
    save_evidence,
    save_niche_pack,
    update_niche_run_status,
)
from outreach_mvp.intelligence.knowledge_pack_synthesis import (
    KnowledgePackSynthesisResponseError,
    KnowledgePackSynthesisResult,
    KnowledgePackSynthesisStatus,
)
from outreach_mvp.intelligence.research_plan import BaselineResearchPlanner, NicheResearchPlan
from outreach_mvp.intelligence.research_plan_execution import (
    PlanQueryExecution,
    ResearchPlanExecutionError,
    ResearchPlanExecutionResult,
)
from outreach_mvp.intelligence.research_plan_relevance import (
    ResearchPlanRelevanceError,
    ResearchPlanRelevanceResult,
)
from outreach_mvp.intelligence.research_execution import ResearchQueryExecutionResult
from outreach_mvp.models.evidence import FactEvidenceRecord
from outreach_mvp.models.niche_pack import NicheKnowledgePack
from outreach_mvp.niche_intelligence.contract import (
    NicheIntelligenceRequest,
    NicheIntelligenceRunStatus,
    PersistenceIntegrityError,
    RunNotFoundError,
)
from outreach_mvp.niche_intelligence.pipeline import (
    NicheIntelligencePipelineExecutionError,
    NicheIntelligencePipelineIntegrityError,
    NicheIntelligencePipelineLifecycleError,
    SequentialNicheIntelligencePipeline,
    SqliteNicheIntelligencePipelineStore,
)
from test_niche_pack import evidence_record, pack_data


STARTED_AT = datetime(2026, 8, 9, 12, 0, tzinfo=timezone.utc)
COMPLETED_AT = datetime(2026, 8, 9, 12, 30, tzinfo=timezone.utc)


def request_for(variant: str = "hvac") -> NicheIntelligenceRequest:
    data = pack_data(variant)
    return NicheIntelligenceRequest(
        niche=data["niche"],
        geography=data["geography"],
        available_services=data["available_services"],
        campaign_constraints={"max_sources": 3},
    )


def connection(db_path: Path):
    scope = connection_scope(db_path)
    conn = scope.__enter__()
    apply_migrations(conn)
    return _ManagedConnection(scope, conn)


class _ManagedConnection:
    def __init__(self, scope, conn) -> None:
        self._scope = scope
        self._conn = conn

    def __enter__(self):
        return self._conn

    def __exit__(self, exc_type, exc, traceback):
        return self._scope.__exit__(exc_type, exc, traceback)


def seed_pending_run(db_path: Path, request: NicheIntelligenceRequest | None = None) -> None:
    request = request or request_for()
    with connection(db_path) as conn:
        create_project(
            conn,
            project_id="project_1",
            niche=request.niche,
            geography=request.geography,
            available_services=request.available_services,
            campaign_constraints=request.campaign_constraints,
            created_at=STARTED_AT,
            updated_at=STARTED_AT,
        )
        create_niche_run(
            conn,
            run_id="run_1",
            project_id="project_1",
            status=NicheRunStatus.PENDING,
            schema_version="0.1",
            started_at=STARTED_AT,
        )


def fact_from_pack(record: dict) -> FactEvidenceRecord:
    return FactEvidenceRecord.model_validate(record)


def facts_for_pack(pack: NicheKnowledgePack, *, include_not_relevant: bool = True) -> list[FactEvidenceRecord]:
    facts = [FactEvidenceRecord.model_validate(record.model_dump(mode="json")) for record in pack.source_evidence]
    if include_not_relevant:
        facts.append(fact_from_pack(evidence_record("ev_not_relevant", "Synthetic not relevant research history fact")))
    return facts


def execution_result(plan: NicheResearchPlan, facts: list[FactEvidenceRecord]) -> ResearchPlanExecutionResult:
    question = plan.questions[0]
    query = question.search_queries[0]
    query_result = ResearchQueryExecutionResult(
        query_id=query.query_id,
        query=query.query,
        search_results_received=1,
        pages_attempted=1,
        pages_processed=1,
        passages_processed=1,
        candidates_extracted=len(facts),
        candidates_verified=len(facts),
        facts=facts,
        issues=[],
    )
    return ResearchPlanExecutionResult(
        plan_id=plan.plan_id,
        niche=plan.niche,
        geography=plan.geography,
        max_queries=11,
        queries_available=sum(len(question.search_queries) for question in plan.questions),
        queries_attempted=1,
        queries_completed=1,
        query_executions=[
            PlanQueryExecution(
                area=question.area,
                question_id=question.question_id,
                query_id=query.query_id,
                pass_number=1,
                result=query_result,
            )
        ],
        issues=[],
        facts=facts,
        areas_attempted=[question.area],
        areas_with_facts=[question.area],
    )


def relevance_result(plan: NicheResearchPlan) -> ResearchPlanRelevanceResult:
    return ResearchPlanRelevanceResult(
        plan_id=plan.plan_id,
        niche=plan.niche,
        geography=plan.geography,
        questions_available=len(plan.questions),
        questions_with_facts=0,
        questions_evaluated=0,
        facts_evaluated=0,
        directly_relevant_count=0,
        supporting_context_count=0,
        not_relevant_count=0,
        question_results=[],
        issues=[],
    )


class RecordingPlanner:
    def __init__(self) -> None:
        self.calls: list[NicheIntelligenceRequest] = []
        self._planner = BaselineResearchPlanner()

    def plan(self, request: NicheIntelligenceRequest) -> NicheResearchPlan:
        self.calls.append(request)
        return self._planner.plan(request)


class RecordingPlanExecutor:
    def __init__(self, pack: NicheKnowledgePack | None = None, error: Exception | None = None) -> None:
        self.calls: list[NicheResearchPlan] = []
        self.error = error
        self.pack = pack or NicheKnowledgePack.model_validate(pack_data())
        self.last_execution: ResearchPlanExecutionResult | None = None

    def execute(self, plan: NicheResearchPlan) -> ResearchPlanExecutionResult:
        self.calls.append(plan)
        if self.error is not None:
            raise self.error
        self.last_execution = execution_result(plan, facts_for_pack(self.pack))
        return self.last_execution


class RecordingRelevanceAnalyzer:
    def __init__(self, error: Exception | None = None) -> None:
        self.calls: list[tuple[NicheResearchPlan, ResearchPlanExecutionResult]] = []
        self.error = error

    def analyze(
        self,
        plan: NicheResearchPlan,
        execution: ResearchPlanExecutionResult,
    ) -> ResearchPlanRelevanceResult:
        self.calls.append((plan, execution))
        if self.error is not None:
            raise self.error
        return relevance_result(plan)


class RecordingSynthesizer:
    def __init__(
        self,
        *,
        pack: NicheKnowledgePack | None = None,
        status: KnowledgePackSynthesisStatus = KnowledgePackSynthesisStatus.COMPLETE,
        error: Exception | None = None,
        construct_invalid_complete: bool = False,
    ) -> None:
        self.calls: list[tuple[NicheResearchPlan, ResearchPlanRelevanceResult]] = []
        self.pack = pack or NicheKnowledgePack.model_validate(pack_data())
        self.status = status
        self.error = error
        self.construct_invalid_complete = construct_invalid_complete

    def synthesize(
        self,
        plan: NicheResearchPlan,
        relevance: ResearchPlanRelevanceResult,
    ) -> KnowledgePackSynthesisResult:
        self.calls.append((plan, relevance))
        if self.error is not None:
            raise self.error
        if self.construct_invalid_complete:
            return KnowledgePackSynthesisResult.model_construct(
                plan_id=plan.plan_id,
                niche=plan.niche,
                geography=plan.geography,
                status=KnowledgePackSynthesisStatus.COMPLETE,
                pack=None,
                incomplete_areas=[],
                insufficient_evidence_areas=[],
                issues=[],
            )
        return KnowledgePackSynthesisResult(
            plan_id=plan.plan_id,
            niche=plan.niche,
            geography=plan.geography,
            status=self.status,
            pack=self.pack if self.status is KnowledgePackSynthesisStatus.COMPLETE else None,
            incomplete_areas=[],
            insufficient_evidence_areas=[],
            issues=[],
        )


def pipeline(
    db_path: Path,
    *,
    pack: NicheKnowledgePack | None = None,
    executor: RecordingPlanExecutor | None = None,
    relevance: RecordingRelevanceAnalyzer | None = None,
    synthesizer: RecordingSynthesizer | None = None,
):
    pack = pack or NicheKnowledgePack.model_validate(pack_data())
    planner = RecordingPlanner()
    executor = executor or RecordingPlanExecutor(pack)
    relevance = relevance or RecordingRelevanceAnalyzer()
    synthesizer = synthesizer or RecordingSynthesizer(pack=pack)
    value = SequentialNicheIntelligencePipeline(
        store=SqliteNicheIntelligencePipelineStore(db_path=db_path),
        planner=planner,
        plan_executor=executor,
        relevance_analyzer=relevance,
        synthesizer=synthesizer,
        clock=lambda: COMPLETED_AT,
    )
    return value, planner, executor, relevance, synthesizer


def test_pending_run_executes_successfully_and_persists_pack_and_facts(tmp_path: Path) -> None:
    db_path = tmp_path / "outreach.db"
    seed_pending_run(db_path)
    pack = NicheKnowledgePack.model_validate(pack_data())
    app_pipeline, planner, executor, relevance, synthesizer = pipeline(db_path, pack=pack)

    result = app_pipeline.execute("run_1")

    assert result.run.status is NicheIntelligenceRunStatus.COMPLETED
    assert result.run.completed_at == COMPLETED_AT
    assert result.pack == pack
    assert len(planner.calls) == 1
    assert len(executor.calls) == 1
    assert len(relevance.calls) == 1
    assert len(synthesizer.calls) == 1
    with connection(db_path) as conn:
        persisted_run = get_niche_run(conn, "run_1")
        persisted_pack = get_latest_niche_pack(conn, "run_1")
        persisted_facts = list_evidence(conn, "run_1")
    assert persisted_run is not None
    assert persisted_run.status is NicheRunStatus.COMPLETED
    assert persisted_pack == pack
    assert {fact.id for fact in persisted_facts} == {
        *(record.id for record in pack.source_evidence),
        "ev_not_relevant",
    }


def test_get_result_reloads_pack_from_persistence_not_memory(tmp_path: Path) -> None:
    db_path = tmp_path / "outreach.db"
    seed_pending_run(db_path)
    pack = NicheKnowledgePack.model_validate(pack_data())
    app_pipeline, *_ = pipeline(db_path, pack=pack)

    app_pipeline.execute("run_1")
    reloaded = SqliteNicheIntelligencePipelineStore(db_path=db_path).get_result("run_1")

    assert reloaded.run.status is NicheIntelligenceRunStatus.COMPLETED
    assert reloaded.pack == pack


def test_pack_source_evidence_must_be_subset_of_persisted_canonical_facts(tmp_path: Path) -> None:
    db_path = tmp_path / "outreach.db"
    seed_pending_run(db_path)
    pack = NicheKnowledgePack.model_validate(pack_data())
    executor = RecordingPlanExecutor(pack)

    def execute_without_first_pack_fact(plan: NicheResearchPlan) -> ResearchPlanExecutionResult:
        executor.calls.append(plan)
        return execution_result(plan, facts_for_pack(pack)[1:])

    executor.execute = execute_without_first_pack_fact
    app_pipeline, *_ = pipeline(db_path, pack=pack, executor=executor)

    with pytest.raises(NicheIntelligencePipelineExecutionError):
        app_pipeline.execute("run_1")

    with connection(db_path) as conn:
        run = get_niche_run(conn, "run_1")
        assert run is not None
        assert run.status is NicheRunStatus.FAILED
        assert get_latest_niche_pack(conn, "run_1") is None


def test_duplicate_evidence_conflict_fails_without_false_completed_state(tmp_path: Path) -> None:
    db_path = tmp_path / "outreach.db"
    seed_pending_run(db_path)
    pack = NicheKnowledgePack.model_validate(pack_data())
    with connection(db_path) as conn:
        save_evidence(conn, run_id="run_1", evidence_record=pack.source_evidence[0], created_at=STARTED_AT)
    app_pipeline, *_ = pipeline(db_path, pack=pack)

    with pytest.raises(NicheIntelligencePipelineExecutionError):
        app_pipeline.execute("run_1")

    with connection(db_path) as conn:
        run = get_niche_run(conn, "run_1")
        assert run is not None
        assert run.status is NicheRunStatus.FAILED
        assert get_latest_niche_pack(conn, "run_1") is None


def test_complete_synthesis_without_pack_is_integrity_failure(tmp_path: Path) -> None:
    db_path = tmp_path / "outreach.db"
    seed_pending_run(db_path)
    synthesizer = RecordingSynthesizer(construct_invalid_complete=True)
    app_pipeline, *_ = pipeline(db_path, synthesizer=synthesizer)

    with pytest.raises(NicheIntelligencePipelineIntegrityError):
        app_pipeline.execute("run_1")

    with connection(db_path) as conn:
        run = get_niche_run(conn, "run_1")
        assert run is not None
        assert run.status is NicheRunStatus.FAILED


@pytest.mark.parametrize(
    "status",
    [
        KnowledgePackSynthesisStatus.INCOMPLETE_RESEARCH,
        KnowledgePackSynthesisStatus.INSUFFICIENT_EVIDENCE,
        KnowledgePackSynthesisStatus.SYNTHESIS_FAILED,
    ],
)
def test_non_complete_synthesis_marks_run_failed_without_pack(
    tmp_path: Path,
    status: KnowledgePackSynthesisStatus,
) -> None:
    db_path = tmp_path / "outreach.db"
    seed_pending_run(db_path)
    app_pipeline, *_ = pipeline(db_path, synthesizer=RecordingSynthesizer(status=status))

    result = app_pipeline.execute("run_1")

    assert result.run.status is NicheIntelligenceRunStatus.FAILED
    assert result.pack is None
    with connection(db_path) as conn:
        assert get_latest_niche_pack(conn, "run_1") is None


def test_expected_research_execution_failure_marks_failed_and_skips_downstream(tmp_path: Path) -> None:
    db_path = tmp_path / "outreach.db"
    seed_pending_run(db_path)
    executor = RecordingPlanExecutor(error=ResearchPlanExecutionError("safe failure"))
    relevance = RecordingRelevanceAnalyzer()
    synthesizer = RecordingSynthesizer()
    app_pipeline, _, _, _, _ = pipeline(db_path, executor=executor, relevance=relevance, synthesizer=synthesizer)

    with pytest.raises(NicheIntelligencePipelineExecutionError):
        app_pipeline.execute("run_1")

    assert relevance.calls == []
    assert synthesizer.calls == []
    with connection(db_path) as conn:
        run = get_niche_run(conn, "run_1")
    assert run is not None
    assert run.status is NicheRunStatus.FAILED


def test_expected_relevance_failure_marks_failed_and_skips_synthesis(tmp_path: Path) -> None:
    db_path = tmp_path / "outreach.db"
    seed_pending_run(db_path)
    relevance = RecordingRelevanceAnalyzer(error=ResearchPlanRelevanceError("safe failure"))
    synthesizer = RecordingSynthesizer()
    app_pipeline, *_ = pipeline(db_path, relevance=relevance, synthesizer=synthesizer)

    with pytest.raises(NicheIntelligencePipelineExecutionError):
        app_pipeline.execute("run_1")

    assert synthesizer.calls == []
    with connection(db_path) as conn:
        run = get_niche_run(conn, "run_1")
    assert run is not None
    assert run.status is NicheRunStatus.FAILED


def test_expected_synthesis_adapter_failure_marks_failed(tmp_path: Path) -> None:
    db_path = tmp_path / "outreach.db"
    seed_pending_run(db_path)
    synthesizer = RecordingSynthesizer(error=KnowledgePackSynthesisResponseError("safe failure"))
    app_pipeline, *_ = pipeline(db_path, synthesizer=synthesizer)

    with pytest.raises(NicheIntelligencePipelineExecutionError):
        app_pipeline.execute("run_1")

    with connection(db_path) as conn:
        run = get_niche_run(conn, "run_1")
    assert run is not None
    assert run.status is NicheRunStatus.FAILED


def test_completed_run_is_not_rerun(tmp_path: Path) -> None:
    db_path = tmp_path / "outreach.db"
    seed_pending_run(db_path)
    pack = NicheKnowledgePack.model_validate(pack_data())
    with connection(db_path) as conn:
        for fact in facts_for_pack(pack):
            save_evidence(conn, run_id="run_1", evidence_record=fact, created_at=COMPLETED_AT)
        save_niche_pack(conn, run_id="run_1", niche_pack=pack, created_at=COMPLETED_AT)
        update_niche_run_status(conn, run_id="run_1", status=NicheRunStatus.COMPLETED, completed_at=COMPLETED_AT)
    app_pipeline, planner, executor, relevance, synthesizer = pipeline(db_path, pack=pack)

    result = app_pipeline.execute("run_1")

    assert result.run.status is NicheIntelligenceRunStatus.COMPLETED
    assert result.pack == pack
    assert planner.calls == []
    assert executor.calls == []
    assert relevance.calls == []
    assert synthesizer.calls == []


@pytest.mark.parametrize("status", [NicheRunStatus.RUNNING, NicheRunStatus.FAILED])
def test_running_and_failed_runs_cannot_execute_again(tmp_path: Path, status: NicheRunStatus) -> None:
    db_path = tmp_path / "outreach.db"
    seed_pending_run(db_path)
    with connection(db_path) as conn:
        update_niche_run_status(
            conn,
            run_id="run_1",
            status=status,
            error_message="previous failure" if status is NicheRunStatus.FAILED else None,
        )
    app_pipeline, planner, *_ = pipeline(db_path)

    with pytest.raises(NicheIntelligencePipelineLifecycleError):
        app_pipeline.execute("run_1")

    assert planner.calls == []


def test_unknown_run_raises_not_found(tmp_path: Path) -> None:
    app_pipeline, *_ = pipeline(tmp_path / "outreach.db")

    with pytest.raises(RunNotFoundError):
        app_pipeline.execute("missing")


def test_request_identity_and_available_services_are_preserved(tmp_path: Path) -> None:
    db_path = tmp_path / "outreach.db"
    request = request_for("dental")
    seed_pending_run(db_path, request)
    pack = NicheKnowledgePack.model_validate(pack_data("dental"))
    app_pipeline, planner, *_ = pipeline(db_path, pack=pack)

    app_pipeline.execute("run_1")

    assert planner.calls[0].niche == "Dental clinics"
    assert planner.calls[0].geography == "Florida"
    assert planner.calls[0].available_services == ["Appointment follow-up", "Website conversion cleanup"]
    with connection(db_path) as conn:
        persisted_pack = get_latest_niche_pack(conn, "run_1")
    assert persisted_pack is not None
    assert persisted_pack.available_services == ["Appointment follow-up", "Website conversion cleanup"]


def test_canonical_facts_are_not_mutated(tmp_path: Path) -> None:
    db_path = tmp_path / "outreach.db"
    seed_pending_run(db_path)
    pack = NicheKnowledgePack.model_validate(pack_data())
    executor = RecordingPlanExecutor(pack)
    app_pipeline, *_ = pipeline(db_path, pack=pack, executor=executor)

    app_pipeline.execute("run_1")

    assert executor.last_execution is not None
    before = [fact.model_dump(mode="json") for fact in facts_for_pack(pack)]
    after = [fact.model_dump(mode="json") for fact in executor.last_execution.facts]
    assert after == before


@pytest.mark.parametrize("variant", ["hvac", "dental", "banquet"])
def test_three_niche_pipeline_portability_persists_and_reloads(
    tmp_path: Path,
    variant: str,
) -> None:
    db_path = tmp_path / f"{variant}.db"
    request = request_for(variant)
    seed_pending_run(db_path, request)
    pack = NicheKnowledgePack.model_validate(pack_data(variant))
    app_pipeline, *_ = pipeline(db_path, pack=pack)

    result = app_pipeline.execute("run_1")
    reloaded = SqliteNicheIntelligencePipelineStore(db_path=db_path).get_result("run_1")

    assert result.run.status is NicheIntelligenceRunStatus.COMPLETED
    assert reloaded.pack == pack


def test_no_orchestration_retry_after_stage_failure(tmp_path: Path) -> None:
    db_path = tmp_path / "outreach.db"
    seed_pending_run(db_path)
    executor = RecordingPlanExecutor(error=ResearchPlanExecutionError("safe failure"))
    app_pipeline, _, executor, *_ = pipeline(db_path, executor=executor)

    with pytest.raises(NicheIntelligencePipelineExecutionError):
        app_pipeline.execute("run_1")

    assert len(executor.calls) == 1


def test_claim_is_atomic_between_store_instances(tmp_path: Path) -> None:
    path = tmp_path / "claim.db"
    seed_pending_run(path)
    first = SqliteNicheIntelligencePipelineStore(db_path=path)
    second = SqliteNicheIntelligencePipelineStore(db_path=path)
    assert first.load_request_for_run("run_1")[0].status.value == "pending"
    assert second.load_request_for_run("run_1")[0].status.value == "pending"
    first.mark_running("run_1")
    with pytest.raises(NicheIntelligencePipelineLifecycleError):
        second.mark_running("run_1")


def test_pack_cannot_replace_canonical_payload(tmp_path: Path) -> None:
    path = tmp_path / "conflict.db"
    seed_pending_run(path)
    pack = NicheKnowledgePack.model_validate(pack_data())
    canonical = facts_for_pack(pack)
    canonical[0] = canonical[0].model_copy(update={"claim": "Different canonical claim"})
    store = SqliteNicheIntelligencePipelineStore(db_path=path)
    with pytest.raises(PersistenceIntegrityError):
        store.persist_success(run_id="run_1", facts=canonical, pack=pack, completed_at=COMPLETED_AT)


def test_http_sqlite_integration_smoke(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from outreach_mvp.api.app import create_app
    from outreach_mvp.niche_intelligence.service import PersistedNicheIntelligenceService

    path = tmp_path / "http-smoke.db"
    app_pipeline, planner, executor, relevance, synthesizer = pipeline(path)
    service = PersistedNicheIntelligenceService(db_path=path)
    with TestClient(create_app(service=service, pipeline=app_pipeline)) as client:
        created = client.post("/v1/niche-intelligence/runs", json=request_for().model_dump(mode="json"))
        assert created.status_code == 202
        run_id = created.json()["run_id"]
        url = f"/v1/niche-intelligence/runs/{run_id}"
        executed = client.post(url + "/execute")
        assert executed.status_code == 200
        assert executed.json()["run"]["status"] == "completed"
        assert client.post(url + "/execute").json() == executed.json()
        assert all(len(stage.calls) == 1 for stage in (planner, executor, relevance, synthesizer))
    with connection(path) as conn:
        assert "ev_not_relevant" in {fact.id for fact in list_evidence(conn, run_id)}
    fresh_service = PersistedNicheIntelligenceService(db_path=path)
    with TestClient(create_app(service=fresh_service)) as fresh:
        assert fresh.get(url + "/result").json() == executed.json()


def test_final_pack_write_rolls_back_evidence(tmp_path: Path) -> None:
    path = tmp_path / "atomic.db"
    seed_pending_run(path)
    with connection(path) as conn:
        conn.execute("CREATE TRIGGER deny_pack BEFORE INSERT ON niche_packs BEGIN SELECT RAISE(ABORT, 'test failure'); END;")
    app_pipeline, *_ = pipeline(path)
    with pytest.raises(NicheIntelligencePipelineExecutionError):
        app_pipeline.execute("run_1")
    with connection(path) as conn:
        assert list_evidence(conn, "run_1") == []
        assert get_latest_niche_pack(conn, "run_1") is None
        assert get_niche_run(conn, "run_1").status is NicheRunStatus.FAILED
