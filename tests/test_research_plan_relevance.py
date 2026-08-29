from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
import builtins
import inspect
import os
import subprocess
import time

import pytest
from pydantic import ValidationError

import outreach_mvp.intelligence.research_plan_relevance as plan_relevance_module
from outreach_mvp.intelligence.relevance import (
    FactRelevanceDecision,
    FactRelevanceInputError,
    FactRelevanceResponseError,
    ResearchRelevanceContext,
    RelevanceVerdict,
)
from outreach_mvp.intelligence.research_execution import ResearchQueryExecutionResult
from outreach_mvp.intelligence.research_plan import (
    BaselineResearchPlanner,
    NicheResearchPlan,
    ResearchArea,
    SearchQuery,
)
from outreach_mvp.intelligence.research_plan_execution import (
    PlanQueryExecution,
    ResearchPlanExecutionIssue,
    ResearchPlanExecutionIssueKind,
    ResearchPlanExecutionResult,
)
from outreach_mvp.intelligence.research_plan_relevance import (
    QuestionFactRelevance,
    QuestionRelevanceResult,
    ResearchPlanRelevanceAnalyzer,
    ResearchPlanRelevanceIntegrityError,
    ResearchPlanRelevanceIssue,
    ResearchPlanRelevanceIssueKind,
    ResearchPlanRelevanceLimits,
    ResearchPlanRelevanceResult,
    SequentialResearchPlanRelevanceAnalyzer,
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


def fact(
    *,
    fact_id: str = "fact_001",
    claim: str = "The source directly states the claim.",
    evidence_text: str = "The source directly states the claim.",
    confidence: float = 0.9,
) -> FactEvidenceRecord:
    return FactEvidenceRecord(
        id=fact_id,
        classification=EvidenceClassification.FACT,
        claim=claim,
        source=SourceEvidence(
            url="https://example.test/source",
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
) -> ResearchQueryExecutionResult:
    returned_facts = [] if facts is None else facts
    return ResearchQueryExecutionResult(
        query_id=query.query_id,
        query=query.query,
        search_results_received=1 if returned_facts else 0,
        pages_attempted=1 if returned_facts else 0,
        pages_processed=1 if returned_facts else 0,
        passages_processed=1 if returned_facts else 0,
        candidates_extracted=len(returned_facts),
        candidates_verified=len(returned_facts),
        facts=returned_facts,
        issues=[],
    )


def plan_query_execution(
    generated_plan: NicheResearchPlan,
    *,
    question_index: int = 0,
    query_index: int = 0,
    facts: list[FactEvidenceRecord] | None = None,
    question_id: str | None = None,
    area: ResearchArea | None = None,
    query_id: str | None = None,
) -> PlanQueryExecution:
    question = generated_plan.questions[question_index]
    query = question.search_queries[query_index]
    result_query = SearchQuery(query_id=query.query_id if query_id is None else query_id, query=query.query)
    return PlanQueryExecution(
        area=question.area if area is None else area,
        question_id=question.question_id if question_id is None else question_id,
        query_id=query.query_id if query_id is None else query_id,
        pass_number=1 if query_index == 0 else 2,
        result=query_result(result_query, facts=facts),
    )


def execution_result(
    generated_plan: NicheResearchPlan,
    *,
    query_executions: list[PlanQueryExecution] | None = None,
    issues: list[ResearchPlanExecutionIssue] | None = None,
) -> ResearchPlanExecutionResult:
    executions = [] if query_executions is None else query_executions
    result_issues = [] if issues is None else issues
    facts_by_id: dict[str, FactEvidenceRecord] = {}
    facts: list[FactEvidenceRecord] = []
    areas_attempted: list[ResearchArea] = []
    areas_with_facts: list[ResearchArea] = []
    for execution in executions:
        _append_once(areas_attempted, execution.area)
        if execution.result.facts:
            _append_once(areas_with_facts, execution.area)
        for item in execution.result.facts:
            existing = facts_by_id.get(item.id)
            if existing is None:
                facts_by_id[item.id] = item
                facts.append(item)
    for issue in result_issues:
        _append_once(areas_attempted, issue.area)
    return ResearchPlanExecutionResult(
        plan_id=generated_plan.plan_id,
        niche=generated_plan.niche,
        geography=generated_plan.geography,
        max_queries=22,
        queries_available=sum(len(question.search_queries) for question in generated_plan.questions),
        queries_attempted=len(executions) + len(result_issues),
        queries_completed=len(executions),
        query_executions=executions,
        issues=result_issues,
        facts=facts,
        areas_attempted=areas_attempted,
        areas_with_facts=areas_with_facts,
    )


def search_failure_issue(generated_plan: NicheResearchPlan, question_index: int = 0) -> ResearchPlanExecutionIssue:
    question = generated_plan.questions[question_index]
    query = question.search_queries[0]
    return ResearchPlanExecutionIssue(
        area=question.area,
        question_id=question.question_id,
        query_id=query.query_id,
        kind=ResearchPlanExecutionIssueKind.QUERY_SEARCH_FAILED,
    )


def _append_once(values: list[ResearchArea], value: ResearchArea) -> None:
    if value not in values:
        values.append(value)


class FakeFactRelevanceEvaluator:
    def __init__(
        self,
        *,
        verdicts_by_fact_id: dict[str, RelevanceVerdict] | None = None,
        errors_by_call: dict[int, Exception] | None = None,
        reorder: bool = False,
        wrong_decisions: list[FactRelevanceDecision] | None = None,
    ) -> None:
        self.verdicts_by_fact_id = verdicts_by_fact_id or {}
        self.errors_by_call = errors_by_call or {}
        self.reorder = reorder
        self.wrong_decisions = wrong_decisions
        self.calls: list[tuple[ResearchRelevanceContext, list[FactEvidenceRecord]]] = []

    def evaluate(
        self,
        context: ResearchRelevanceContext,
        facts: Sequence[FactEvidenceRecord],
    ) -> list[FactRelevanceDecision]:
        fact_list = list(facts)
        self.calls.append((context, fact_list))
        call_number = len(self.calls)
        error = self.errors_by_call.get(call_number)
        if error is not None:
            raise error
        if self.wrong_decisions is not None:
            return self.wrong_decisions
        decisions = [
            FactRelevanceDecision(
                fact_id=item.id,
                verdict=self.verdicts_by_fact_id.get(item.id, RelevanceVerdict.DIRECTLY_RELEVANT),
                confidence=0.8,
                rationale=f"Mocked relevance for {item.id}.",
            )
            for item in fact_list
        ]
        return list(reversed(decisions)) if self.reorder else decisions


def analyzer(
    evaluator: FakeFactRelevanceEvaluator | None = None,
    *,
    max_facts_per_evaluation: int = 8,
) -> SequentialResearchPlanRelevanceAnalyzer:
    return SequentialResearchPlanRelevanceAnalyzer(
        evaluator=evaluator or FakeFactRelevanceEvaluator(),
        limits=ResearchPlanRelevanceLimits(max_facts_per_evaluation=max_facts_per_evaluation),
    )


def test_valid_relevance_limits_and_defaults() -> None:
    assert ResearchPlanRelevanceLimits().max_facts_per_evaluation == 8
    assert ResearchPlanRelevanceLimits(max_facts_per_evaluation=1).max_facts_per_evaluation == 1
    assert ResearchPlanRelevanceLimits(max_facts_per_evaluation=20).max_facts_per_evaluation == 20


@pytest.mark.parametrize("value", [0, -1, 21])
def test_invalid_relevance_limits_fail(value: int) -> None:
    with pytest.raises(ValidationError):
        ResearchPlanRelevanceLimits(max_facts_per_evaluation=value)


def test_extra_relevance_limit_field_rejected() -> None:
    with pytest.raises(ValidationError):
        ResearchPlanRelevanceLimits(max_facts_per_evaluation=8, retries=1)


def test_valid_question_fact_assessment_and_source_queries() -> None:
    assessment = QuestionFactRelevance(
        fact=fact(),
        verdict=RelevanceVerdict.SUPPORTING_CONTEXT,
        confidence=0.7,
        rationale="Useful context.",
        source_query_ids=["query_1", "query_2"],
    )

    assert assessment.source_query_ids == ["query_1", "query_2"]


def test_question_fact_assessment_rejects_blank_duplicate_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        QuestionFactRelevance(
            fact=fact(),
            verdict=RelevanceVerdict.NOT_RELEVANT,
            confidence=0.7,
            rationale=" ",
            source_query_ids=["query_1"],
        )
    with pytest.raises(ValidationError):
        QuestionFactRelevance(
            fact=fact(),
            verdict=RelevanceVerdict.NOT_RELEVANT,
            confidence=0.7,
            rationale="Not relevant.",
            source_query_ids=["query_1", "query_1"],
        )
    with pytest.raises(ValidationError):
        QuestionFactRelevance(
            fact=fact(),
            verdict=RelevanceVerdict.NOT_RELEVANT,
            confidence=0.7,
            rationale="Not relevant.",
            source_query_ids=["query_1"],
            fact_id="duplicate identity",
        )


def test_valid_question_relevance_result_complete_or_partial() -> None:
    complete = QuestionRelevanceResult(
        area=ResearchArea.ECONOMICS,
        question_id="research_question_1",
        question="What should be researched?",
        complete=True,
        assessments=[
            QuestionFactRelevance(
                fact=fact(),
                verdict=RelevanceVerdict.DIRECTLY_RELEVANT,
                confidence=0.8,
                rationale="Direct.",
                source_query_ids=["query_1"],
            )
        ],
    )
    partial = complete.model_copy(update={"complete": False})

    assert complete.complete is True
    assert partial.complete is False


def test_question_relevance_result_rejects_duplicates_blank_and_extra() -> None:
    assessment = QuestionFactRelevance(
        fact=fact(),
        verdict=RelevanceVerdict.DIRECTLY_RELEVANT,
        confidence=0.8,
        rationale="Direct.",
        source_query_ids=["query_1"],
    )
    with pytest.raises(ValidationError):
        QuestionRelevanceResult(
            area=ResearchArea.ECONOMICS,
            question_id=" ",
            question="What should be researched?",
            complete=True,
            assessments=[assessment],
        )
    with pytest.raises(ValidationError):
        QuestionRelevanceResult(
            area=ResearchArea.ECONOMICS,
            question_id="research_question_1",
            question="What should be researched?",
            complete=True,
            assessments=[assessment, assessment],
        )
    with pytest.raises(ValidationError):
        QuestionRelevanceResult(
            area=ResearchArea.ECONOMICS,
            question_id="research_question_1",
            question="What should be researched?",
            complete=True,
            assessments=[assessment],
            source_query_ids=["not here"],
        )


def test_valid_relevance_issue_and_issue_kind() -> None:
    issue = ResearchPlanRelevanceIssue(
        area=ResearchArea.ECONOMICS,
        question_id="research_question_1",
        fact_ids=["fact_1"],
        kind=ResearchPlanRelevanceIssueKind.RELEVANCE_EVALUATION_FAILED,
        batch_number=1,
    )

    assert issue.kind is ResearchPlanRelevanceIssueKind.RELEVANCE_EVALUATION_FAILED


def test_relevance_issue_rejects_blank_duplicate_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        ResearchPlanRelevanceIssue(
            area=ResearchArea.ECONOMICS,
            question_id=" ",
            fact_ids=["fact_1"],
            kind=ResearchPlanRelevanceIssueKind.RELEVANCE_EVALUATION_FAILED,
        )
    with pytest.raises(ValidationError):
        ResearchPlanRelevanceIssue(
            area=ResearchArea.ECONOMICS,
            question_id="research_question_1",
            fact_ids=["fact_1", "fact_1"],
            kind=ResearchPlanRelevanceIssueKind.RELEVANCE_EVALUATION_FAILED,
        )
    with pytest.raises(ValidationError):
        ResearchPlanRelevanceIssue(
            area=ResearchArea.ECONOMICS,
            question_id="research_question_1",
            fact_ids=["fact_1"],
            kind=ResearchPlanRelevanceIssueKind.RELEVANCE_EVALUATION_FAILED,
            raw_error="not allowed",
        )


def test_valid_research_plan_relevance_result_and_counts() -> None:
    generated_plan = plan()
    assessment = QuestionFactRelevance(
        fact=fact(),
        verdict=RelevanceVerdict.DIRECTLY_RELEVANT,
        confidence=0.8,
        rationale="Direct.",
        source_query_ids=["query_1"],
    )
    question_result = QuestionRelevanceResult(
        area=generated_plan.questions[0].area,
        question_id=generated_plan.questions[0].question_id,
        question=generated_plan.questions[0].question,
        complete=True,
        assessments=[assessment],
    )
    result = ResearchPlanRelevanceResult(
        plan_id=generated_plan.plan_id,
        niche=generated_plan.niche,
        geography=generated_plan.geography,
        questions_available=len(generated_plan.questions),
        questions_with_facts=1,
        questions_evaluated=1,
        facts_evaluated=1,
        directly_relevant_count=1,
        supporting_context_count=0,
        not_relevant_count=0,
        question_results=[question_result],
        issues=[],
    )

    assert result.facts_evaluated == 1


def test_research_plan_relevance_result_rejects_counter_drift() -> None:
    generated_plan = plan()
    with pytest.raises(ValidationError):
        ResearchPlanRelevanceResult(
            plan_id=generated_plan.plan_id,
            niche=generated_plan.niche,
            geography=generated_plan.geography,
            questions_available=1,
            questions_with_facts=2,
            questions_evaluated=0,
            facts_evaluated=0,
            directly_relevant_count=0,
            supporting_context_count=0,
            not_relevant_count=0,
            question_results=[],
            issues=[],
        )
    with pytest.raises(ValidationError):
        ResearchPlanRelevanceResult(
            plan_id=generated_plan.plan_id,
            niche=generated_plan.niche,
            geography=generated_plan.geography,
            questions_available=1,
            questions_with_facts=1,
            questions_evaluated=2,
            facts_evaluated=0,
            directly_relevant_count=0,
            supporting_context_count=0,
            not_relevant_count=0,
            question_results=[],
            issues=[],
        )
    with pytest.raises(ValidationError):
        ResearchPlanRelevanceResult(
            plan_id=generated_plan.plan_id,
            niche=generated_plan.niche,
            geography=generated_plan.geography,
            questions_available=1,
            questions_with_facts=0,
            questions_evaluated=0,
            facts_evaluated=1,
            directly_relevant_count=0,
            supporting_context_count=0,
            not_relevant_count=0,
            question_results=[],
            issues=[],
        )


def test_analyzer_protocol_shape() -> None:
    generated_plan = plan()
    execution = execution_result(generated_plan)

    protocol: ResearchPlanRelevanceAnalyzer = analyzer()

    assert protocol.analyze(generated_plan, execution).questions_available == len(generated_plan.questions)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("plan_id", "different_plan"),
        ("niche", "Different niche"),
        ("geography", "Different geography"),
    ],
)
def test_plan_execution_identity_mismatch_is_fatal_before_evaluator(field: str, value: str) -> None:
    generated_plan = plan()
    first_fact = fact()
    execution = execution_result(
        generated_plan,
        query_executions=[plan_query_execution(generated_plan, facts=[first_fact])],
    ).model_copy(update={field: value})
    fake = FakeFactRelevanceEvaluator()

    with pytest.raises(ResearchPlanRelevanceIntegrityError):
        analyzer(fake).analyze(generated_plan, execution)

    assert fake.calls == []


def test_query_attribution_unknown_question_area_mismatch_or_query_mismatch_is_fatal() -> None:
    generated_plan = plan()
    first_fact = fact()

    unknown_question_execution = plan_query_execution(
        generated_plan,
        facts=[first_fact],
        question_id="unknown_question",
    )
    with pytest.raises(ResearchPlanRelevanceIntegrityError):
        analyzer().analyze(
            generated_plan,
            execution_result(generated_plan, query_executions=[unknown_question_execution]),
        )

    wrong_area_execution = plan_query_execution(
        generated_plan,
        facts=[first_fact],
        area=ResearchArea.CUSTOMER_ACQUISITION,
    )
    with pytest.raises(ResearchPlanRelevanceIntegrityError):
        analyzer().analyze(
            generated_plan,
            execution_result(generated_plan, query_executions=[wrong_area_execution]),
        )

    wrong_query_execution = plan_query_execution(
        generated_plan,
        facts=[first_fact],
        query_id="search_query_not_in_question",
    )
    with pytest.raises(ResearchPlanRelevanceIntegrityError):
        analyzer().analyze(
            generated_plan,
            execution_result(generated_plan, query_executions=[wrong_query_execution]),
        )


def test_facts_grouped_by_question_and_same_question_duplicate_facts_dedupe() -> None:
    generated_plan = plan()
    shared = fact(fact_id="fact_shared")
    second = fact(fact_id="fact_second")
    executions = [
        plan_query_execution(generated_plan, query_index=0, facts=[shared, second]),
        plan_query_execution(generated_plan, query_index=1, facts=[shared]),
    ]
    fake = FakeFactRelevanceEvaluator()

    result = analyzer(fake).analyze(
        generated_plan,
        execution_result(generated_plan, query_executions=executions),
    )

    assert len(fake.calls) == 1
    assert [item.id for item in fake.calls[0][1]] == ["fact_shared", "fact_second"]
    assert result.facts_evaluated == 2
    assert result.question_results[0].assessments[0].source_query_ids == [
        generated_plan.questions[0].search_queries[0].query_id,
        generated_plan.questions[0].search_queries[1].query_id,
    ]


def test_same_question_conflicting_duplicate_fact_payload_is_fatal() -> None:
    generated_plan = plan()
    conflict_a = fact(fact_id="fact_conflict", claim="First claim.")
    conflict_b = fact(fact_id="fact_conflict", claim="Second claim.")
    executions = [
        plan_query_execution(generated_plan, query_index=0, facts=[conflict_a]),
        plan_query_execution(generated_plan, query_index=1, facts=[conflict_b]),
    ]
    drifted_execution = ResearchPlanExecutionResult.model_construct(
        plan_id=generated_plan.plan_id,
        niche=generated_plan.niche,
        geography=generated_plan.geography,
        max_queries=22,
        queries_available=sum(len(question.search_queries) for question in generated_plan.questions),
        queries_attempted=len(executions),
        queries_completed=len(executions),
        query_executions=executions,
        issues=[],
        facts=[conflict_a],
        areas_attempted=[generated_plan.questions[0].area],
        areas_with_facts=[generated_plan.questions[0].area],
    )

    with pytest.raises(ResearchPlanRelevanceIntegrityError):
        analyzer().analyze(generated_plan, drifted_execution)


def test_cross_question_duplicate_fact_is_evaluated_separately_with_different_verdicts() -> None:
    generated_plan = plan()
    shared = fact(fact_id="fact_shared")
    executions = [
        plan_query_execution(generated_plan, question_index=1, facts=[shared]),
        plan_query_execution(generated_plan, question_index=2, facts=[shared]),
    ]

    class ContextAwareEvaluator(FakeFactRelevanceEvaluator):
        def evaluate(
            self,
            context: ResearchRelevanceContext,
            facts: Sequence[FactEvidenceRecord],
        ) -> list[FactRelevanceDecision]:
            self.calls.append((context, list(facts)))
            verdict = (
                RelevanceVerdict.NOT_RELEVANT
                if context.area is ResearchArea.ECONOMICS
                else RelevanceVerdict.DIRECTLY_RELEVANT
            )
            return [
                FactRelevanceDecision(
                    fact_id=facts[0].id,
                    verdict=verdict,
                    confidence=0.8,
                    rationale="Question-relative mocked verdict.",
                )
            ]

    fake = ContextAwareEvaluator()
    result = analyzer(fake).analyze(
        generated_plan,
        execution_result(generated_plan, query_executions=executions),
    )

    assert len(fake.calls) == 2
    assert [call[0].area for call in fake.calls] == [
        ResearchArea.ECONOMICS,
        ResearchArea.CUSTOMER_ACQUISITION,
    ]
    assert [assessment.verdict for qr in result.question_results for assessment in qr.assessments] == [
        RelevanceVerdict.NOT_RELEVANT,
        RelevanceVerdict.DIRECTLY_RELEVANT,
    ]
    assert [assessment.fact.id for qr in result.question_results for assessment in qr.assessments] == [
        "fact_shared",
        "fact_shared",
    ]


def test_zero_fact_search_failure_and_unattempted_questions_make_no_evaluator_call() -> None:
    generated_plan = plan()
    zero_fact_execution = plan_query_execution(generated_plan, facts=[])
    execution = execution_result(
        generated_plan,
        query_executions=[zero_fact_execution],
        issues=[search_failure_issue(generated_plan, question_index=1)],
    )
    fake = FakeFactRelevanceEvaluator()

    result = analyzer(fake).analyze(generated_plan, execution)

    assert fake.calls == []
    assert result.questions_available == len(generated_plan.questions)
    assert result.questions_with_facts == 0
    assert result.question_results == []


def test_context_uses_plan_and_research_question_fields_exactly() -> None:
    generated_plan = plan()
    first_fact = fact()
    fake = FakeFactRelevanceEvaluator()

    analyzer(fake).analyze(
        generated_plan,
        execution_result(
            generated_plan,
            query_executions=[plan_query_execution(generated_plan, question_index=1, facts=[first_fact])],
        ),
    )

    seen_context = fake.calls[0][0]
    question = generated_plan.questions[1]
    assert seen_context.niche == generated_plan.niche
    assert seen_context.geography == generated_plan.geography
    assert seen_context.area == question.area
    assert seen_context.question_id == question.question_id
    assert seen_context.question == question.question


@pytest.mark.parametrize(
    ("fact_count", "chunk_size", "expected_sizes"),
    [(8, 8, [8]), (9, 8, [8, 1]), (16, 8, [8, 8]), (5, 2, [2, 2, 1])],
)
def test_deterministic_batching_respects_limits_without_overlap(
    fact_count: int,
    chunk_size: int,
    expected_sizes: list[int],
) -> None:
    generated_plan = plan()
    facts = [fact(fact_id=f"fact_{index}") for index in range(fact_count)]
    fake = FakeFactRelevanceEvaluator()

    result = analyzer(fake, max_facts_per_evaluation=chunk_size).analyze(
        generated_plan,
        execution_result(
            generated_plan,
            query_executions=[plan_query_execution(generated_plan, facts=facts)],
        ),
    )

    assert [len(call[1]) for call in fake.calls] == expected_sizes
    assert [item.id for call in fake.calls for item in call[1]] == [item.id for item in facts]
    assert [assessment.fact.id for assessment in result.question_results[0].assessments] == [
        item.id for item in facts
    ]


def test_reordered_evaluator_decisions_restore_original_fact_order() -> None:
    generated_plan = plan()
    facts = [fact(fact_id="fact_a"), fact(fact_id="fact_b")]
    fake = FakeFactRelevanceEvaluator(reorder=True)

    result = analyzer(fake).analyze(
        generated_plan,
        execution_result(
            generated_plan,
            query_executions=[plan_query_execution(generated_plan, facts=facts)],
        ),
    )

    assert [assessment.fact.id for assessment in result.question_results[0].assessments] == [
        "fact_a",
        "fact_b",
    ]


@pytest.mark.parametrize(
    "wrong_decisions",
    [
        [FactRelevanceDecision(fact_id="unknown", verdict="NOT_RELEVANT", confidence=0.8, rationale="Bad.")],
        [
            FactRelevanceDecision(fact_id="fact_a", verdict="NOT_RELEVANT", confidence=0.8, rationale="Bad."),
            FactRelevanceDecision(fact_id="fact_a", verdict="NOT_RELEVANT", confidence=0.8, rationale="Bad."),
        ],
        [],
    ],
)
def test_evaluator_output_integrity_failures_are_fatal(wrong_decisions: list[FactRelevanceDecision]) -> None:
    generated_plan = plan()
    facts = [fact(fact_id="fact_a"), fact(fact_id="fact_b")]
    fake = FakeFactRelevanceEvaluator(wrong_decisions=wrong_decisions)

    with pytest.raises(ResearchPlanRelevanceIntegrityError):
        analyzer(fake).analyze(
            generated_plan,
            execution_result(
                generated_plan,
                query_executions=[plan_query_execution(generated_plan, facts=facts)],
            ),
        )


def test_fact_relevance_input_error_is_fatal_and_stops_later_calls() -> None:
    generated_plan = plan()
    executions = [
        plan_query_execution(generated_plan, question_index=0, facts=[fact(fact_id="fact_a")]),
        plan_query_execution(generated_plan, question_index=1, facts=[fact(fact_id="fact_b")]),
    ]
    fake = FakeFactRelevanceEvaluator(errors_by_call={1: FactRelevanceInputError("bad config")})

    with pytest.raises(ResearchPlanRelevanceIntegrityError):
        analyzer(fake).analyze(
            generated_plan,
            execution_result(generated_plan, query_executions=executions),
        )

    assert len(fake.calls) == 1


def test_fact_relevance_response_error_records_sanitized_issue_and_continues() -> None:
    generated_plan = plan()
    executions = [
        plan_query_execution(generated_plan, question_index=0, facts=[fact(fact_id="fact_a")]),
        plan_query_execution(generated_plan, question_index=1, facts=[fact(fact_id="fact_b")]),
    ]
    fake = FakeFactRelevanceEvaluator(
        errors_by_call={1: FactRelevanceResponseError("RAW MODEL OUTPUT SHOULD NOT LEAK")}
    )

    result = analyzer(fake).analyze(
        generated_plan,
        execution_result(generated_plan, query_executions=executions),
    )

    assert len(fake.calls) == 2
    assert len(result.issues) == 1
    assert result.issues[0].fact_ids == ["fact_a"]
    assert result.issues[0].kind is ResearchPlanRelevanceIssueKind.RELEVANCE_EVALUATION_FAILED
    assert "RAW MODEL OUTPUT" not in str(result.issues[0])
    assert result.question_results[0].complete is False
    assert result.question_results[1].complete is True
    assert result.questions_evaluated == 1


def test_partial_question_failure_retains_successful_assessments_and_marks_incomplete() -> None:
    generated_plan = plan()
    facts = [fact(fact_id=f"fact_{index}") for index in range(10)]
    fake = FakeFactRelevanceEvaluator(errors_by_call={2: FactRelevanceResponseError("provider failed")})

    result = analyzer(fake, max_facts_per_evaluation=8).analyze(
        generated_plan,
        execution_result(
            generated_plan,
            query_executions=[plan_query_execution(generated_plan, facts=facts)],
        ),
    )

    assert [len(call[1]) for call in fake.calls] == [8, 2]
    assert len(result.question_results[0].assessments) == 8
    assert result.question_results[0].complete is False
    assert result.questions_evaluated == 0
    assert result.facts_evaluated == 8
    assert result.issues[0].fact_ids == ["fact_8", "fact_9"]


def test_full_success_counts_verdicts_and_completes_question() -> None:
    generated_plan = plan()
    facts = [fact(fact_id="fact_direct"), fact(fact_id="fact_support"), fact(fact_id="fact_not")]
    fake = FakeFactRelevanceEvaluator(
        verdicts_by_fact_id={
            "fact_direct": RelevanceVerdict.DIRECTLY_RELEVANT,
            "fact_support": RelevanceVerdict.SUPPORTING_CONTEXT,
            "fact_not": RelevanceVerdict.NOT_RELEVANT,
        }
    )

    result = analyzer(fake).analyze(
        generated_plan,
        execution_result(
            generated_plan,
            query_executions=[plan_query_execution(generated_plan, facts=facts)],
        ),
    )

    assert result.question_results[0].complete is True
    assert result.questions_evaluated == 1
    assert result.directly_relevant_count == 1
    assert result.supporting_context_count == 1
    assert result.not_relevant_count == 1
    assert [assessment.rationale for assessment in result.question_results[0].assessments] == [
        "Mocked relevance for fact_direct.",
        "Mocked relevance for fact_support.",
        "Mocked relevance for fact_not.",
    ]


def test_question_results_assessments_issues_and_source_queries_preserve_order() -> None:
    generated_plan = plan()
    first = fact(fact_id="fact_first")
    second = fact(fact_id="fact_second")
    third = fact(fact_id="fact_third")
    executions = [
        plan_query_execution(generated_plan, question_index=1, facts=[third]),
        plan_query_execution(generated_plan, question_index=0, query_index=0, facts=[first]),
        plan_query_execution(generated_plan, question_index=0, query_index=1, facts=[second, first]),
    ]
    fake = FakeFactRelevanceEvaluator(errors_by_call={2: FactRelevanceResponseError("second issue")})

    result = analyzer(fake).analyze(
        generated_plan,
        execution_result(generated_plan, query_executions=executions),
    )

    assert [question_result.area for question_result in result.question_results] == [
        generated_plan.questions[0].area,
        generated_plan.questions[1].area,
    ]
    assert [assessment.fact.id for assessment in result.question_results[0].assessments] == [
        "fact_first",
        "fact_second",
    ]
    assert result.question_results[0].assessments[0].source_query_ids == [
        generated_plan.questions[0].search_queries[0].query_id,
        generated_plan.questions[0].search_queries[1].query_id,
    ]
    assert [issue.question_id for issue in result.issues] == [generated_plan.questions[1].question_id]


def test_live_observed_economics_regression_retains_not_relevant_fact() -> None:
    generated_plan = plan()
    economics_index = 1
    observed = fact(
        fact_id="fact_ai_receptionist",
        claim="Customer Service Rep AI answers calls and books jobs 24/7 so you never miss an opportunity.",
        evidence_text="Customer Service Rep AI answers calls and books jobs 24/7 so you never miss an opportunity.",
    )
    fake = FakeFactRelevanceEvaluator(
        verdicts_by_fact_id={"fact_ai_receptionist": RelevanceVerdict.NOT_RELEVANT}
    )

    result = analyzer(fake).analyze(
        generated_plan,
        execution_result(
            generated_plan,
            query_executions=[
                plan_query_execution(generated_plan, question_index=economics_index, facts=[observed])
            ],
        ),
    )

    assessment = result.question_results[0].assessments[0]
    assert assessment.fact == observed
    assert result.question_results[0].area is ResearchArea.ECONOMICS
    assert result.question_results[0].question_id == generated_plan.questions[economics_index].question_id
    assert assessment.source_query_ids == [generated_plan.questions[economics_index].search_queries[0].query_id]
    assert assessment.verdict is RelevanceVerdict.NOT_RELEVANT
    assert assessment.confidence == 0.8
    assert assessment.rationale == "Mocked relevance for fact_ai_receptionist."


def test_hvac_dental_banquet_portability_without_niche_branches() -> None:
    plans = [
        plan(niche="HVAC contractors", geography="Ohio"),
        plan(niche="Dental clinics", geography="Florida", available_services=["Website development"]),
        plan(niche="Banquet halls", geography="Texas", available_services=["Lead capture automation"]),
    ]

    for generated_plan in plans:
        fake = FakeFactRelevanceEvaluator()
        result = analyzer(fake).analyze(
            generated_plan,
            execution_result(
                generated_plan,
                query_executions=[plan_query_execution(generated_plan, facts=[fact()])],
            ),
        )
        assert result.niche == generated_plan.niche
        assert result.geography == generated_plan.geography
        assert len(fake.calls) == 1


def test_inputs_and_outputs_are_not_mutated() -> None:
    generated_plan = plan()
    first_fact = fact()
    query_execution = plan_query_execution(generated_plan, facts=[first_fact])
    execution = execution_result(generated_plan, query_executions=[query_execution])
    before_plan = generated_plan.model_dump(mode="json")
    before_execution = execution.model_dump(mode="json")
    before_query_execution = query_execution.model_dump(mode="json")
    before_fact = first_fact.model_dump(mode="json")
    fake = FakeFactRelevanceEvaluator()

    result = analyzer(fake).analyze(generated_plan, execution)

    assert generated_plan.model_dump(mode="json") == before_plan
    assert execution.model_dump(mode="json") == before_execution
    assert query_execution.model_dump(mode="json") == before_query_execution
    assert first_fact.model_dump(mode="json") == before_fact
    assert fake.calls[0][1][0].model_dump(mode="json") == before_fact
    assert result.question_results[0].assessments[0].fact.model_dump(mode="json") == before_fact


def test_no_external_side_effects(monkeypatch: pytest.MonkeyPatch) -> None:
    generated_plan = plan()
    fake = FakeFactRelevanceEvaluator()

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("external side effect attempted")

    monkeypatch.setattr(subprocess, "run", fail)
    monkeypatch.setattr(time, "sleep", fail)
    monkeypatch.setattr(os, "system", fail)

    original_open = builtins.open

    def guarded_open(file: object, mode: str = "r", *args: object, **kwargs: object) -> object:
        if any(flag in mode for flag in ("w", "a", "+", "x")):
            raise AssertionError("file write attempted")
        return original_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)

    result = analyzer(fake).analyze(
        generated_plan,
        execution_result(
            generated_plan,
            query_executions=[plan_query_execution(generated_plan, facts=[fact()])],
        ),
    )

    assert result.facts_evaluated == 1


def test_module_has_no_provider_retry_or_later_stage_coupling() -> None:
    source = inspect.getsource(plan_relevance_module)

    forbidden_terms = [
        "Ollama",
        "httpx",
        "SearXNG",
        "FastAPI",
        "sqlite3",
        "n8n",
        "NicheKnowledgePack",
        "InferenceEvidenceRecord",
        "sleep",
        "backoff",
        "retry",
        "async",
        "Thread",
        "Pool",
        "create_task",
        "open(",
        "subprocess",
    ]
    for term in forbidden_terms:
        assert term not in source
