from __future__ import annotations

from datetime import datetime, timezone
import builtins
import inspect
import os
import sqlite3
import subprocess
import time

import pytest
from pydantic import ValidationError

from outreach_mvp.intelligence.research_execution import (
    ResearchExecutionIntegrityError,
    ResearchExecutionIssue,
    ResearchExecutionIssueKind,
    ResearchExecutionSearchError,
    ResearchExecutionStage,
    ResearchQueryExecutionResult,
)
from outreach_mvp.intelligence.research_plan import (
    REQUIRED_RESEARCH_AREAS,
    BaselineResearchPlanner,
    NicheResearchPlan,
    ResearchArea,
    SearchQuery,
)
import outreach_mvp.intelligence.research_plan_execution as plan_execution_module
from outreach_mvp.intelligence.research_plan_execution import (
    DEFAULT_MAX_PLAN_QUERIES,
    MAX_PLAN_QUERIES_UPPER_BOUND,
    PlanQueryExecution,
    ResearchPlanExecutionIntegrityError,
    ResearchPlanExecutionIssue,
    ResearchPlanExecutionIssueKind,
    ResearchPlanExecutionLimits,
    ResearchPlanExecutionResult,
    ResearchPlanExecutor,
    SequentialResearchPlanExecutor,
)
from outreach_mvp.models.evidence import EvidenceClassification, FactEvidenceRecord, SourceEvidence
from outreach_mvp.niche_intelligence.contract import NicheIntelligenceRequest


NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def request(
    *,
    niche: str = "HVAC contractors",
    geography: str = "Ohio",
    available_services: list[str] | None = None,
) -> NicheIntelligenceRequest:
    return NicheIntelligenceRequest(
        niche=niche,
        geography=geography,
        available_services=available_services
        or ["Website development", "Lead capture automation"],
    )


def plan(
    *,
    niche: str = "HVAC contractors",
    geography: str = "Ohio",
    available_services: list[str] | None = None,
) -> NicheResearchPlan:
    return BaselineResearchPlanner().plan(
        request(
            niche=niche,
            geography=geography,
            available_services=available_services,
        )
    )


def one_query_per_question_plan() -> NicheResearchPlan:
    generated = plan()
    payload = generated.model_dump(mode="python")
    for question in payload["questions"]:
        question["search_queries"] = question["search_queries"][:1]
    return NicheResearchPlan(**payload)


def fact(
    *,
    fact_id: str = "fact_001",
    claim: str = "The source directly states the claim.",
    evidence_text: str = "Directly stated source text.",
    confidence: float = 0.9,
) -> FactEvidenceRecord:
    return FactEvidenceRecord(
        id=fact_id,
        classification=EvidenceClassification.FACT,
        claim=claim,
        source=SourceEvidence(
            url="https://example.com/source",
            source_type="public_web_page",
            retrieved_at=NOW,
            evidence_text=evidence_text,
        ),
        based_on=[],
        rationale=None,
        confidence=confidence,
    )


def query_result(
    query: SearchQuery,
    *,
    facts: list[FactEvidenceRecord] | None = None,
    issues: list[ResearchExecutionIssue] | None = None,
    query_id: str | None = None,
) -> ResearchQueryExecutionResult:
    returned_facts = [] if facts is None else facts
    return ResearchQueryExecutionResult(
        query_id=query.query_id if query_id is None else query_id,
        query=query.query,
        search_results_received=1 if returned_facts else 0,
        pages_attempted=1 if returned_facts else 0,
        pages_processed=1 if returned_facts else 0,
        passages_processed=1 if returned_facts else 0,
        candidates_extracted=len(returned_facts),
        candidates_verified=len(returned_facts),
        facts=returned_facts,
        issues=[] if issues is None else issues,
    )


class FakeResearchQueryExecutor:
    def __init__(self, outcomes: dict[str, ResearchQueryExecutionResult | Exception] | None = None) -> None:
        self.outcomes = outcomes or {}
        self.calls: list[SearchQuery] = []

    def execute(self, query: SearchQuery) -> ResearchQueryExecutionResult:
        self.calls.append(query)
        outcome = self.outcomes.get(query.query_id)
        if isinstance(outcome, Exception):
            raise outcome
        if outcome is not None:
            return outcome
        return query_result(query)


def first_query(generated_plan: NicheResearchPlan, index: int = 0) -> SearchQuery:
    return generated_plan.questions[index].search_queries[0]


def second_query(generated_plan: NicheResearchPlan, index: int = 0) -> SearchQuery:
    return generated_plan.questions[index].search_queries[1]


def execution_issue() -> ResearchExecutionIssue:
    return ResearchExecutionIssue(
        stage=ResearchExecutionStage.FETCH,
        kind=ResearchExecutionIssueKind.FETCH_FAILED,
        source_url="https://example.com/source",
    )


def test_plan_executor_protocol_shape() -> None:
    assert issubclass(SequentialResearchPlanExecutor, object)

    def accepts_protocol(executor: ResearchPlanExecutor) -> ResearchPlanExecutor:
        return executor

    fake = FakeResearchQueryExecutor()
    assert accepts_protocol(SequentialResearchPlanExecutor(query_executor=fake))


def test_default_plan_execution_limits() -> None:
    limits = ResearchPlanExecutionLimits()

    assert limits.max_queries == DEFAULT_MAX_PLAN_QUERIES


@pytest.mark.parametrize("max_queries", [1, 11, MAX_PLAN_QUERIES_UPPER_BOUND])
def test_valid_plan_execution_limits(max_queries: int) -> None:
    assert ResearchPlanExecutionLimits(max_queries=max_queries).max_queries == max_queries


@pytest.mark.parametrize("max_queries", [0, -1, MAX_PLAN_QUERIES_UPPER_BOUND + 1])
def test_invalid_plan_execution_limits_fail(max_queries: int) -> None:
    with pytest.raises(ValidationError):
        ResearchPlanExecutionLimits(max_queries=max_queries)


def test_extra_plan_execution_limit_field_rejected() -> None:
    with pytest.raises(ValidationError):
        ResearchPlanExecutionLimits(max_queries=1, max_pages=2)


def test_valid_plan_query_execution() -> None:
    generated_plan = plan()
    question = generated_plan.questions[0]
    query = question.search_queries[0]
    result = query_result(query)

    execution = PlanQueryExecution(
        area=question.area,
        question_id=question.question_id,
        query_id=query.query_id,
        pass_number=1,
        result=result,
    )

    assert execution.result is result


def test_plan_query_execution_pass_number_two_allowed() -> None:
    generated_plan = plan()
    question = generated_plan.questions[0]
    query = question.search_queries[1]

    execution = PlanQueryExecution(
        area=question.area,
        question_id=question.question_id,
        query_id=query.query_id,
        pass_number=2,
        result=query_result(query),
    )

    assert execution.pass_number == 2


@pytest.mark.parametrize("pass_number", [0, 3])
def test_plan_query_execution_rejects_invalid_pass_number(pass_number: int) -> None:
    generated_plan = plan()
    question = generated_plan.questions[0]
    query = question.search_queries[0]
    with pytest.raises(ValidationError):
        PlanQueryExecution(
            area=question.area,
            question_id=question.question_id,
            query_id=query.query_id,
            pass_number=pass_number,
            result=query_result(query),
        )


def test_plan_query_execution_rejects_mismatched_result_query_id() -> None:
    generated_plan = plan()
    question = generated_plan.questions[0]
    query = question.search_queries[0]
    with pytest.raises(ValidationError):
        PlanQueryExecution(
            area=question.area,
            question_id=question.question_id,
            query_id=query.query_id,
            pass_number=1,
            result=query_result(query, query_id="different_query"),
        )


def test_plan_issue_rejects_blank_ids() -> None:
    with pytest.raises(ValidationError):
        ResearchPlanExecutionIssue(
            area=ResearchArea.PAIN_POINTS,
            question_id=" ",
            query_id="query_1",
            kind=ResearchPlanExecutionIssueKind.QUERY_SEARCH_FAILED,
        )


def test_plan_result_rejects_inconsistent_counters() -> None:
    generated_plan = plan()
    with pytest.raises(ValidationError):
        ResearchPlanExecutionResult(
            plan_id=generated_plan.plan_id,
            niche=generated_plan.niche,
            geography=generated_plan.geography,
            max_queries=1,
            queries_available=1,
            queries_attempted=1,
            queries_completed=2,
            query_executions=[],
            issues=[],
            facts=[],
            areas_attempted=[],
            areas_with_facts=[],
        )


def test_plan_result_rejects_attempts_above_budget() -> None:
    generated_plan = plan()
    with pytest.raises(ValidationError):
        ResearchPlanExecutionResult(
            plan_id=generated_plan.plan_id,
            niche=generated_plan.niche,
            geography=generated_plan.geography,
            max_queries=1,
            queries_available=2,
            queries_attempted=2,
            queries_completed=0,
            query_executions=[],
            issues=[
                ResearchPlanExecutionIssue(
                    area=ResearchArea.PAIN_POINTS,
                    question_id="q1",
                    query_id="search_query_1",
                    kind=ResearchPlanExecutionIssueKind.QUERY_SEARCH_FAILED,
                ),
                ResearchPlanExecutionIssue(
                    area=ResearchArea.PAIN_POINTS,
                    question_id="q2",
                    query_id="search_query_2",
                    kind=ResearchPlanExecutionIssueKind.QUERY_SEARCH_FAILED,
                ),
            ],
            facts=[],
            areas_attempted=[],
            areas_with_facts=[],
        )


def test_plan_result_rejects_areas_with_facts_outside_attempted() -> None:
    generated_plan = plan()
    with pytest.raises(ValidationError):
        ResearchPlanExecutionResult(
            plan_id=generated_plan.plan_id,
            niche=generated_plan.niche,
            geography=generated_plan.geography,
            max_queries=1,
            queries_available=1,
            queries_attempted=0,
            queries_completed=0,
            query_executions=[],
            issues=[],
            facts=[],
            areas_attempted=[],
            areas_with_facts=[ResearchArea.PAIN_POINTS],
        )


def test_plan_result_rejects_duplicate_attempted_query_ids() -> None:
    generated_plan = plan()
    question = generated_plan.questions[0]
    query = question.search_queries[0]
    execution = PlanQueryExecution(
        area=question.area,
        question_id=question.question_id,
        query_id=query.query_id,
        pass_number=1,
        result=query_result(query),
    )

    with pytest.raises(ValidationError):
        ResearchPlanExecutionResult(
            plan_id=generated_plan.plan_id,
            niche=generated_plan.niche,
            geography=generated_plan.geography,
            max_queries=2,
            queries_available=2,
            queries_attempted=2,
            queries_completed=1,
            query_executions=[execution],
            issues=[
                ResearchPlanExecutionIssue(
                    area=question.area,
                    question_id=question.question_id,
                    query_id=query.query_id,
                    kind=ResearchPlanExecutionIssueKind.QUERY_SEARCH_FAILED,
                )
            ],
            facts=[],
            areas_attempted=[question.area],
            areas_with_facts=[],
        )


def test_plan_result_rejects_drifted_area_summaries() -> None:
    generated_plan = plan()
    question = generated_plan.questions[0]
    query = question.search_queries[0]
    query_fact = fact()
    execution = PlanQueryExecution(
        area=question.area,
        question_id=question.question_id,
        query_id=query.query_id,
        pass_number=1,
        result=query_result(query, facts=[query_fact]),
    )

    with pytest.raises(ValidationError):
        ResearchPlanExecutionResult(
            plan_id=generated_plan.plan_id,
            niche=generated_plan.niche,
            geography=generated_plan.geography,
            max_queries=1,
            queries_available=1,
            queries_attempted=1,
            queries_completed=1,
            query_executions=[execution],
            issues=[],
            facts=[query_fact],
            areas_attempted=[question.area],
            areas_with_facts=[],
        )


def test_execute_default_budget_runs_first_query_for_each_area_only() -> None:
    generated_plan = plan()
    fake = FakeResearchQueryExecutor()
    executor = SequentialResearchPlanExecutor(query_executor=fake)

    result = executor.execute(generated_plan)

    assert [call.query_id for call in fake.calls] == [
        question.search_queries[0].query_id for question in generated_plan.questions
    ]
    assert result.queries_available == 22
    assert result.max_queries == 11
    assert result.queries_attempted == 11
    assert result.queries_completed == 11
    assert result.issues == []
    assert result.facts == []
    assert result.areas_attempted == list(REQUIRED_RESEARCH_AREAS)
    assert result.areas_with_facts == []


def test_max_queries_one_runs_only_first_question() -> None:
    generated_plan = plan()
    fake = FakeResearchQueryExecutor()
    executor = SequentialResearchPlanExecutor(
        query_executor=fake,
        limits=ResearchPlanExecutionLimits(max_queries=1),
    )

    result = executor.execute(generated_plan)

    assert [call.query_id for call in fake.calls] == [first_query(generated_plan, 0).query_id]
    assert result.queries_attempted == 1
    assert result.queries_completed == 1
    assert result.issues == []
    assert result.areas_attempted == [generated_plan.questions[0].area]


def test_max_queries_one_search_failure_consumes_budget_without_fallback() -> None:
    generated_plan = plan()
    failing = first_query(generated_plan, 0)
    fake = FakeResearchQueryExecutor({failing.query_id: ResearchExecutionSearchError()})
    executor = SequentialResearchPlanExecutor(
        query_executor=fake,
        limits=ResearchPlanExecutionLimits(max_queries=1),
    )

    result = executor.execute(generated_plan)

    assert [call.query_id for call in fake.calls] == [failing.query_id]
    assert result.queries_attempted == 1
    assert result.queries_completed == 0
    assert len(result.issues) == 1
    assert result.facts == []


def test_execute_respects_lower_query_budget() -> None:
    generated_plan = plan()
    fake = FakeResearchQueryExecutor()
    executor = SequentialResearchPlanExecutor(
        query_executor=fake,
        limits=ResearchPlanExecutionLimits(max_queries=5),
    )

    result = executor.execute(generated_plan)

    assert [call.query_id for call in fake.calls] == [
        question.search_queries[0].query_id for question in generated_plan.questions[:5]
    ]
    assert result.queries_attempted == 5
    assert result.queries_completed == 5
    assert result.areas_attempted == list(REQUIRED_RESEARCH_AREAS[:5])


def test_max_queries_twelve_runs_all_first_pass_before_zero_fact_fallback() -> None:
    generated_plan = plan()
    outcomes = {}
    for index, question in enumerate(generated_plan.questions):
        first = question.search_queries[0]
        if index == 0:
            outcomes[first.query_id] = query_result(first)
        else:
            outcomes[first.query_id] = query_result(
                first,
                facts=[fact(fact_id=f"fact_area_{index}")],
            )
    fallback = second_query(generated_plan, 0)
    outcomes[fallback.query_id] = query_result(fallback, facts=[fact(fact_id="fact_fallback")])
    fake = FakeResearchQueryExecutor(outcomes)
    executor = SequentialResearchPlanExecutor(
        query_executor=fake,
        limits=ResearchPlanExecutionLimits(max_queries=12),
    )

    result = executor.execute(generated_plan)

    assert [call.query_id for call in fake.calls] == [
        *(question.search_queries[0].query_id for question in generated_plan.questions),
        fallback.query_id,
    ]
    assert result.query_executions[-1].pass_number == 2
    assert result.queries_attempted == 12
    assert result.queries_completed == 12


def test_search_failure_does_not_preempt_remaining_first_pass_before_fallback() -> None:
    generated_plan = plan()
    failing = first_query(generated_plan, 0)
    fallback = second_query(generated_plan, 0)
    fake = FakeResearchQueryExecutor(
        {
            failing.query_id: ResearchExecutionSearchError(),
            fallback.query_id: query_result(fallback, facts=[fact(fact_id="fact_fallback")]),
        }
    )
    executor = SequentialResearchPlanExecutor(
        query_executor=fake,
        limits=ResearchPlanExecutionLimits(max_queries=12),
    )

    result = executor.execute(generated_plan)

    assert [call.query_id for call in fake.calls] == [
        *(question.search_queries[0].query_id for question in generated_plan.questions),
        fallback.query_id,
    ]
    assert result.issues[0].query_id == failing.query_id
    assert result.query_executions[-1].query_id == fallback.query_id


def test_execute_runs_second_pass_fallback_only_after_first_pass_coverage() -> None:
    generated_plan = plan()
    covered_first = first_query(generated_plan, 0)
    fake = FakeResearchQueryExecutor(
        {
            covered_first.query_id: query_result(
                covered_first,
                facts=[fact(fact_id="fact_covered")],
            )
        }
    )
    executor = SequentialResearchPlanExecutor(
        query_executor=fake,
        limits=ResearchPlanExecutionLimits(max_queries=14),
    )

    result = executor.execute(generated_plan)

    expected_calls = [
        *(question.search_queries[0].query_id for question in generated_plan.questions),
        generated_plan.questions[1].search_queries[1].query_id,
        generated_plan.questions[2].search_queries[1].query_id,
        generated_plan.questions[3].search_queries[1].query_id,
    ]
    assert [call.query_id for call in fake.calls] == expected_calls
    assert all(execution.pass_number == 1 for execution in result.query_executions[:11])
    assert all(execution.pass_number == 2 for execution in result.query_executions[11:])
    assert generated_plan.questions[0].search_queries[1].query_id not in expected_calls


def test_execute_does_not_run_second_query_for_area_with_first_pass_facts() -> None:
    generated_plan = plan()
    first = first_query(generated_plan, 0)
    fake = FakeResearchQueryExecutor({first.query_id: query_result(first, facts=[fact()])})
    executor = SequentialResearchPlanExecutor(
        query_executor=fake,
        limits=ResearchPlanExecutionLimits(max_queries=12),
    )

    executor.execute(generated_plan)

    assert second_query(generated_plan, 0).query_id not in [call.query_id for call in fake.calls]


def test_task14a_issue_with_facts_does_not_trigger_fallback() -> None:
    generated_plan = plan()
    first = first_query(generated_plan, 0)
    fake = FakeResearchQueryExecutor(
        {
            first.query_id: query_result(
                first,
                facts=[fact()],
                issues=[execution_issue()],
            )
        }
    )
    executor = SequentialResearchPlanExecutor(
        query_executor=fake,
        limits=ResearchPlanExecutionLimits(max_queries=12),
    )

    result = executor.execute(generated_plan)

    assert second_query(generated_plan, 0).query_id not in [call.query_id for call in fake.calls]
    assert result.query_executions[0].result.issues == [execution_issue()]
    assert result.areas_with_facts == [generated_plan.questions[0].area]


def test_task14a_issue_with_zero_facts_triggers_fallback() -> None:
    generated_plan = plan()
    first = first_query(generated_plan, 0)
    fallback = second_query(generated_plan, 0)
    fake = FakeResearchQueryExecutor(
        {
            first.query_id: query_result(first, issues=[execution_issue()]),
            fallback.query_id: query_result(fallback, facts=[fact(fact_id="fact_fallback")]),
        }
    )
    executor = SequentialResearchPlanExecutor(
        query_executor=fake,
        limits=ResearchPlanExecutionLimits(max_queries=12),
    )

    result = executor.execute(generated_plan)

    assert fake.calls[-1].query_id == fallback.query_id
    assert result.query_executions[-1].query_id == fallback.query_id
    assert result.facts[0].id == "fact_fallback"


def test_execute_does_not_run_fallback_for_one_query_question() -> None:
    generated_plan = one_query_per_question_plan()
    fake = FakeResearchQueryExecutor()
    executor = SequentialResearchPlanExecutor(
        query_executor=fake,
        limits=ResearchPlanExecutionLimits(max_queries=22),
    )

    result = executor.execute(generated_plan)

    assert result.queries_available == 11
    assert result.queries_attempted == 11
    assert len(fake.calls) == 11


def test_search_failure_records_sanitized_issue_and_continues() -> None:
    generated_plan = plan()
    failing = first_query(generated_plan, 0)
    fake = FakeResearchQueryExecutor({failing.query_id: ResearchExecutionSearchError()})
    executor = SequentialResearchPlanExecutor(query_executor=fake)

    result = executor.execute(generated_plan)

    assert result.queries_attempted == 11
    assert result.queries_completed == 10
    assert result.issues == [
        ResearchPlanExecutionIssue(
            area=generated_plan.questions[0].area,
            question_id=generated_plan.questions[0].question_id,
            query_id=failing.query_id,
            kind=ResearchPlanExecutionIssueKind.QUERY_SEARCH_FAILED,
        )
    ]
    assert str(result.issues[0]).find("Search provider failed") == -1
    assert fake.calls[1].query_id == generated_plan.questions[1].search_queries[0].query_id


def test_search_failure_area_is_eligible_for_second_pass_fallback() -> None:
    generated_plan = plan()
    failing = first_query(generated_plan, 0)
    fallback = second_query(generated_plan, 0)
    fallback_fact = fact(fact_id="fact_fallback")
    fake = FakeResearchQueryExecutor(
        {
            failing.query_id: ResearchExecutionSearchError(),
            fallback.query_id: query_result(fallback, facts=[fallback_fact]),
        }
    )
    executor = SequentialResearchPlanExecutor(
        query_executor=fake,
        limits=ResearchPlanExecutionLimits(max_queries=12),
    )

    result = executor.execute(generated_plan)

    assert fake.calls[-1].query_id == fallback.query_id
    assert result.facts == [fallback_fact]
    assert result.areas_with_facts == [generated_plan.questions[0].area]


def test_successful_query_execution_order_preserves_actual_order_across_failure_and_fallback() -> None:
    generated_plan = plan()
    query_a = first_query(generated_plan, 0)
    query_b = first_query(generated_plan, 1)
    query_c = first_query(generated_plan, 2)
    query_b_fallback = second_query(generated_plan, 1)
    fake = FakeResearchQueryExecutor(
        {
            query_a.query_id: query_result(query_a, facts=[fact(fact_id="fact_a")]),
            query_b.query_id: ResearchExecutionSearchError(),
            query_c.query_id: query_result(query_c, facts=[fact(fact_id="fact_c")]),
            query_b_fallback.query_id: query_result(query_b_fallback, facts=[fact(fact_id="fact_b")]),
        }
    )
    executor = SequentialResearchPlanExecutor(
        query_executor=fake,
        limits=ResearchPlanExecutionLimits(max_queries=12),
    )

    result = executor.execute(generated_plan)

    assert [execution.query_id for execution in result.query_executions[:3]] == [
        query_a.query_id,
        query_c.query_id,
        generated_plan.questions[3].search_queries[0].query_id,
    ]
    assert result.query_executions[-1].query_id == query_b_fallback.query_id
    assert [issue.query_id for issue in result.issues] == [query_b.query_id]


def test_integrity_error_from_query_executor_is_fatal_and_translated() -> None:
    generated_plan = plan()
    failing = first_query(generated_plan, 0)
    fake = FakeResearchQueryExecutor({failing.query_id: ResearchExecutionIntegrityError()})
    executor = SequentialResearchPlanExecutor(query_executor=fake)

    with pytest.raises(ResearchPlanExecutionIntegrityError) as exc_info:
        executor.execute(generated_plan)

    assert isinstance(exc_info.value.__cause__, ResearchExecutionIntegrityError)
    assert len(fake.calls) == 1


def test_unexpected_query_executor_error_propagates() -> None:
    generated_plan = plan()
    failing = first_query(generated_plan, 0)
    fake = FakeResearchQueryExecutor({failing.query_id: RuntimeError("unexpected")})
    executor = SequentialResearchPlanExecutor(query_executor=fake)

    with pytest.raises(RuntimeError, match="unexpected"):
        executor.execute(generated_plan)


def test_mismatched_query_result_id_is_fatal() -> None:
    generated_plan = plan()
    first = first_query(generated_plan, 0)
    fake = FakeResearchQueryExecutor({first.query_id: query_result(first, query_id="other_query")})
    executor = SequentialResearchPlanExecutor(query_executor=fake)

    with pytest.raises(ResearchPlanExecutionIntegrityError):
        executor.execute(generated_plan)


def test_plan_level_facts_deduplicate_by_identical_fact_id_and_payload() -> None:
    generated_plan = plan()
    first = first_query(generated_plan, 0)
    second = first_query(generated_plan, 1)
    shared_fact = fact(fact_id="fact_shared")
    fake = FakeResearchQueryExecutor(
        {
            first.query_id: query_result(first, facts=[shared_fact]),
            second.query_id: query_result(second, facts=[shared_fact]),
        }
    )
    executor = SequentialResearchPlanExecutor(query_executor=fake)

    result = executor.execute(generated_plan)

    assert result.facts == [shared_fact]
    assert result.query_executions[0].result.facts == [shared_fact]
    assert result.query_executions[1].result.facts == [shared_fact]


def test_fact_dedupe_preserves_cross_area_query_attribution() -> None:
    generated_plan = plan()
    economics = generated_plan.questions[1]
    scoring = generated_plan.questions[10]
    shared_fact = fact(fact_id="fact_cross_area")
    fake = FakeResearchQueryExecutor(
        {
            economics.search_queries[0].query_id: query_result(
                economics.search_queries[0],
                facts=[shared_fact],
            ),
            scoring.search_queries[0].query_id: query_result(
                scoring.search_queries[0],
                facts=[shared_fact],
            ),
        }
    )
    executor = SequentialResearchPlanExecutor(query_executor=fake)

    result = executor.execute(generated_plan)

    assert result.facts == [shared_fact]
    economics_execution = next(execution for execution in result.query_executions if execution.area == economics.area)
    scoring_execution = next(execution for execution in result.query_executions if execution.area == scoring.area)
    assert economics_execution.result.facts == [shared_fact]
    assert scoring_execution.result.facts == [shared_fact]


def test_plan_level_duplicate_fact_id_with_different_payload_is_fatal() -> None:
    generated_plan = plan()
    first = first_query(generated_plan, 0)
    second = first_query(generated_plan, 1)
    fake = FakeResearchQueryExecutor(
        {
            first.query_id: query_result(first, facts=[fact(fact_id="fact_conflict", claim="First claim.")]),
            second.query_id: query_result(second, facts=[fact(fact_id="fact_conflict", claim="Second claim.")]),
        }
    )
    executor = SequentialResearchPlanExecutor(query_executor=fake)

    with pytest.raises(ResearchPlanExecutionIntegrityError):
        executor.execute(generated_plan)


def test_plan_result_rejects_duplicate_fact_id_with_different_payload() -> None:
    generated_plan = plan()
    with pytest.raises(ValidationError):
        ResearchPlanExecutionResult(
            plan_id=generated_plan.plan_id,
            niche=generated_plan.niche,
            geography=generated_plan.geography,
            max_queries=1,
            queries_available=1,
            queries_attempted=0,
            queries_completed=0,
            query_executions=[],
            issues=[],
            facts=[
                fact(fact_id="fact_conflict", claim="First claim."),
                fact(fact_id="fact_conflict", claim="Second claim."),
            ],
            areas_attempted=[],
            areas_with_facts=[],
        )


def test_facts_preserve_first_occurrence_order() -> None:
    generated_plan = plan()
    first = first_query(generated_plan, 0)
    second = first_query(generated_plan, 1)
    fact_one = fact(fact_id="fact_001")
    fact_two = fact(fact_id="fact_002")
    fake = FakeResearchQueryExecutor(
        {
            first.query_id: query_result(first, facts=[fact_one]),
            second.query_id: query_result(second, facts=[fact_two, fact_one]),
        }
    )
    executor = SequentialResearchPlanExecutor(query_executor=fake)

    result = executor.execute(generated_plan)

    assert [item.id for item in result.facts] == ["fact_001", "fact_002"]


def test_execution_preserves_plan_attribution() -> None:
    generated_plan = plan()
    first = first_query(generated_plan, 0)
    fake = FakeResearchQueryExecutor({first.query_id: query_result(first, facts=[fact()])})
    executor = SequentialResearchPlanExecutor(query_executor=fake)

    result = executor.execute(generated_plan)
    execution = result.query_executions[0]

    assert execution.area == generated_plan.questions[0].area
    assert execution.question_id == generated_plan.questions[0].question_id
    assert execution.query_id == first.query_id
    assert execution.result.query == first.query


def test_area_with_facts_order_is_deterministic_and_subset_of_attempted() -> None:
    generated_plan = plan()
    first = first_query(generated_plan, 2)
    second = first_query(generated_plan, 4)
    fake = FakeResearchQueryExecutor(
        {
            first.query_id: query_result(first, facts=[fact(fact_id="fact_a")]),
            second.query_id: query_result(second, facts=[fact(fact_id="fact_b")]),
        }
    )
    executor = SequentialResearchPlanExecutor(query_executor=fake)

    result = executor.execute(generated_plan)

    assert result.areas_with_facts == [
        generated_plan.questions[2].area,
        generated_plan.questions[4].area,
    ]
    assert set(result.areas_with_facts).issubset(set(result.areas_attempted))


def test_executor_does_not_mutate_plan_or_query_results() -> None:
    generated_plan = plan()
    first = first_query(generated_plan, 0)
    first_result = query_result(first, facts=[fact()])
    before_plan = generated_plan.model_dump(mode="json")
    before_result = first_result.model_dump(mode="json")
    fake = FakeResearchQueryExecutor({first.query_id: first_result})
    executor = SequentialResearchPlanExecutor(query_executor=fake)

    executor.execute(generated_plan)

    assert generated_plan.model_dump(mode="json") == before_plan
    assert first_result.model_dump(mode="json") == before_result


def test_hvac_dental_and_banquet_plans_execute_without_code_changes() -> None:
    plans = [
        plan(niche="HVAC contractors", geography="Ohio"),
        plan(niche="Dental clinics", geography="Florida", available_services=["Website development"]),
        plan(niche="Banquet halls", geography="Texas", available_services=["Lead capture automation"]),
    ]

    for generated_plan in plans:
        fake = FakeResearchQueryExecutor()
        executor = SequentialResearchPlanExecutor(query_executor=fake)
        result = executor.execute(generated_plan)
        assert result.niche == generated_plan.niche
        assert result.geography == generated_plan.geography
        assert [call.query_id for call in fake.calls] == [
            question.search_queries[0].query_id for question in generated_plan.questions
        ]
        assert result.queries_attempted == 11


def test_execute_makes_no_external_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    generated_plan = plan()
    fake = FakeResearchQueryExecutor()
    executor = SequentialResearchPlanExecutor(
        query_executor=fake,
        limits=ResearchPlanExecutionLimits(max_queries=1),
    )

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("external side effect attempted")

    monkeypatch.setattr(sqlite3, "connect", fail)
    monkeypatch.setattr(subprocess, "run", fail)
    monkeypatch.setattr(time, "sleep", fail)
    monkeypatch.setattr(os, "system", fail)

    original_open = builtins.open

    def guarded_open(file: object, mode: str = "r", *args: object, **kwargs: object) -> object:
        if any(flag in mode for flag in ("w", "a", "+", "x")):
            raise AssertionError("file write attempted")
        return original_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)

    result = executor.execute(generated_plan)

    assert result.queries_attempted == 1


def test_module_has_no_forbidden_runtime_coupling() -> None:
    source = inspect.getsource(plan_execution_module)

    forbidden_terms = [
        "SearchProvider",
        "PageFetcher",
        "Ollama",
        "FastAPI",
        "sqlite3",
        "n8n",
        "NicheKnowledgePack",
        "save_",
        "requests",
        "httpx",
        "sleep",
    ]
    for term in forbidden_terms:
        assert term not in source


def test_scope_does_not_create_later_phase_objects() -> None:
    source = inspect.getsource(plan_execution_module)

    assert "NicheKnowledgePack(" not in source
    assert "InferenceEvidenceRecord(" not in source
    assert "FactEvidenceRecord(" not in source
