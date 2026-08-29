"""Plan-level orchestration of question-relative FACT relevance."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from outreach_mvp.intelligence.relevance import (
    DEFAULT_MAX_RELEVANCE_FACTS,
    MAX_RELEVANCE_FACTS_UPPER_BOUND,
    FactRelevanceDecision,
    FactRelevanceEvaluator,
    FactRelevanceInputError,
    FactRelevanceResponseError,
    ResearchRelevanceContext,
    RelevanceVerdict,
)
from outreach_mvp.intelligence.research_plan import NicheResearchPlan, ResearchArea, ResearchQuestion
from outreach_mvp.intelligence.research_plan_execution import (
    PlanQueryExecution,
    ResearchPlanExecutionResult,
)
from outreach_mvp.models.evidence import FactEvidenceRecord


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ResearchPlanRelevanceLimits(_StrictModel):
    """Bound question-relative FACT batches sent to a relevance evaluator."""

    max_facts_per_evaluation: int = Field(
        default=DEFAULT_MAX_RELEVANCE_FACTS,
        ge=1,
        le=MAX_RELEVANCE_FACTS_UPPER_BOUND,
    )


class ResearchPlanRelevanceIssueKind(StrEnum):
    RELEVANCE_EVALUATION_FAILED = "RELEVANCE_EVALUATION_FAILED"


class QuestionFactRelevance(_StrictModel):
    """One question-relative relevance assessment for a canonical FACT."""

    fact: FactEvidenceRecord
    verdict: RelevanceVerdict
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(max_length=500)
    source_query_ids: list[str] = Field(min_length=1)

    @field_validator("rationale")
    @classmethod
    def rationale_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("rationale must not be blank")
        return value

    @field_validator("source_query_ids")
    @classmethod
    def source_query_ids_must_be_nonblank_and_unique(cls, value: list[str]) -> list[str]:
        if any(not item or not item.strip() for item in value):
            raise ValueError("source_query_ids values must not be blank")
        if len(set(value)) != len(value):
            raise ValueError("source_query_ids values must be unique")
        return value


class QuestionRelevanceResult(_StrictModel):
    """Relevance results for one research question."""

    area: ResearchArea
    question_id: str
    question: str
    complete: bool
    assessments: list[QuestionFactRelevance] = Field(default_factory=list)

    @field_validator("question_id", "question")
    @classmethod
    def required_strings_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("field must not be blank")
        return value

    @model_validator(mode="after")
    def assessment_fact_ids_must_be_unique(self) -> QuestionRelevanceResult:
        fact_ids = [assessment.fact.id for assessment in self.assessments]
        if len(set(fact_ids)) != len(fact_ids):
            raise ValueError("assessment fact IDs must be unique within a question")
        return self


class ResearchPlanRelevanceIssue(_StrictModel):
    """Sanitized recoverable issue from a failed relevance evaluation batch."""

    area: ResearchArea
    question_id: str
    fact_ids: list[str] = Field(min_length=1)
    kind: ResearchPlanRelevanceIssueKind
    batch_number: int | None = Field(default=None, ge=1)

    @field_validator("question_id")
    @classmethod
    def question_id_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("question_id must not be blank")
        return value

    @field_validator("fact_ids")
    @classmethod
    def fact_ids_must_be_nonblank_and_unique(cls, value: list[str]) -> list[str]:
        if any(not item or not item.strip() for item in value):
            raise ValueError("fact_ids values must not be blank")
        if len(set(value)) != len(value):
            raise ValueError("fact_ids values must be unique")
        return value


class ResearchPlanRelevanceResult(_StrictModel):
    """Plan-level result of question-relative FACT relevance analysis."""

    plan_id: str
    niche: str
    geography: str
    questions_available: int = Field(ge=0)
    questions_with_facts: int = Field(ge=0)
    questions_evaluated: int = Field(ge=0)
    facts_evaluated: int = Field(ge=0)
    directly_relevant_count: int = Field(ge=0)
    supporting_context_count: int = Field(ge=0)
    not_relevant_count: int = Field(ge=0)
    question_results: list[QuestionRelevanceResult] = Field(default_factory=list)
    issues: list[ResearchPlanRelevanceIssue] = Field(default_factory=list)

    @field_validator("plan_id", "niche", "geography")
    @classmethod
    def required_strings_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("field must not be blank")
        return value

    @model_validator(mode="after")
    def counters_must_be_consistent(self) -> ResearchPlanRelevanceResult:
        if self.questions_with_facts > self.questions_available:
            raise ValueError("questions_with_facts must not exceed questions_available")
        if self.questions_evaluated > self.questions_with_facts:
            raise ValueError("questions_evaluated must not exceed questions_with_facts")
        if len(self.question_results) != self.questions_with_facts:
            raise ValueError("question_results count must equal questions_with_facts")

        completed_results = [result for result in self.question_results if result.complete]
        if len(completed_results) != self.questions_evaluated:
            raise ValueError("questions_evaluated must equal complete question_results")

        assessment_count = sum(len(result.assessments) for result in self.question_results)
        if assessment_count != self.facts_evaluated:
            raise ValueError("facts_evaluated must equal assessment count")
        if (
            self.directly_relevant_count
            + self.supporting_context_count
            + self.not_relevant_count
            != self.facts_evaluated
        ):
            raise ValueError("verdict counts must sum to facts_evaluated")

        expected_direct = sum(
            1
            for result in self.question_results
            for assessment in result.assessments
            if assessment.verdict is RelevanceVerdict.DIRECTLY_RELEVANT
        )
        expected_supporting = sum(
            1
            for result in self.question_results
            for assessment in result.assessments
            if assessment.verdict is RelevanceVerdict.SUPPORTING_CONTEXT
        )
        expected_not = sum(
            1
            for result in self.question_results
            for assessment in result.assessments
            if assessment.verdict is RelevanceVerdict.NOT_RELEVANT
        )
        if self.directly_relevant_count != expected_direct:
            raise ValueError("directly_relevant_count does not match assessments")
        if self.supporting_context_count != expected_supporting:
            raise ValueError("supporting_context_count does not match assessments")
        if self.not_relevant_count != expected_not:
            raise ValueError("not_relevant_count does not match assessments")
        return self


class ResearchPlanRelevanceError(Exception):
    """Base error for plan-level FACT relevance orchestration."""


class ResearchPlanRelevanceIntegrityError(ResearchPlanRelevanceError):
    """Raised when plan/execution/evaluator invariants are violated."""

    def __init__(self, message: str = "Research plan relevance integrity failure") -> None:
        super().__init__(message)


class ResearchPlanRelevanceAnalyzer(Protocol):
    def analyze(
        self,
        plan: NicheResearchPlan,
        execution: ResearchPlanExecutionResult,
    ) -> ResearchPlanRelevanceResult:
        ...


class SequentialResearchPlanRelevanceAnalyzer:
    """Analyze per-question FACT relevance using an injected evaluator."""

    def __init__(
        self,
        *,
        evaluator: FactRelevanceEvaluator,
        limits: ResearchPlanRelevanceLimits | None = None,
    ) -> None:
        self._evaluator = evaluator
        self._limits = limits or ResearchPlanRelevanceLimits()

    def analyze(
        self,
        plan: NicheResearchPlan,
        execution: ResearchPlanExecutionResult,
    ) -> ResearchPlanRelevanceResult:
        _validate_plan_execution_identity(plan, execution)
        questions_by_id = {question.question_id: question for question in plan.questions}
        groups = _group_facts_by_question(plan, execution, questions_by_id)

        question_results: list[QuestionRelevanceResult] = []
        issues: list[ResearchPlanRelevanceIssue] = []

        for question in plan.questions:
            group = groups.get(question.question_id)
            if group is None:
                continue
            result = self._evaluate_question_group(
                plan=plan,
                question=question,
                group=group,
                issues=issues,
            )
            question_results.append(result)

        return _build_result(
            plan=plan,
            questions_with_facts=len(groups),
            question_results=question_results,
            issues=issues,
        )

    def _evaluate_question_group(
        self,
        *,
        plan: NicheResearchPlan,
        question: ResearchQuestion,
        group: _QuestionFactGroup,
        issues: list[ResearchPlanRelevanceIssue],
    ) -> QuestionRelevanceResult:
        assessments_by_fact_id: dict[str, QuestionFactRelevance] = {}
        complete = True
        context = ResearchRelevanceContext(
            niche=plan.niche,
            geography=plan.geography,
            area=question.area,
            question_id=question.question_id,
            question=question.question,
        )

        for batch_number, fact_batch in enumerate(
            _chunks(group.facts, self._limits.max_facts_per_evaluation),
            start=1,
        ):
            try:
                decisions = self._evaluator.evaluate(context, fact_batch)
            except FactRelevanceInputError as exc:
                raise ResearchPlanRelevanceIntegrityError() from exc
            except FactRelevanceResponseError:
                complete = False
                issues.append(
                    ResearchPlanRelevanceIssue(
                        area=question.area,
                        question_id=question.question_id,
                        fact_ids=[fact.id for fact in fact_batch],
                        kind=ResearchPlanRelevanceIssueKind.RELEVANCE_EVALUATION_FAILED,
                        batch_number=batch_number,
                    )
                )
                continue

            for decision in _validate_decisions_for_batch(decisions, fact_batch):
                fact = group.facts_by_id[decision.fact_id]
                assessments_by_fact_id[decision.fact_id] = QuestionFactRelevance(
                    fact=fact,
                    verdict=decision.verdict,
                    confidence=decision.confidence,
                    rationale=decision.rationale,
                    source_query_ids=group.source_query_ids_by_fact_id[decision.fact_id],
                )

        assessments = [
            assessments_by_fact_id[fact.id]
            for fact in group.facts
            if fact.id in assessments_by_fact_id
        ]
        return QuestionRelevanceResult(
            area=question.area,
            question_id=question.question_id,
            question=question.question,
            complete=complete,
            assessments=assessments,
        )


class _QuestionFactGroup:
    def __init__(self) -> None:
        self.facts: list[FactEvidenceRecord] = []
        self.facts_by_id: dict[str, FactEvidenceRecord] = {}
        self.source_query_ids_by_fact_id: dict[str, list[str]] = {}

    def add(self, *, fact: FactEvidenceRecord, query_id: str) -> None:
        existing = self.facts_by_id.get(fact.id)
        if existing is not None:
            if _fact_payload(existing) != _fact_payload(fact):
                raise ResearchPlanRelevanceIntegrityError("Duplicate fact IDs must have identical payloads")
            _append_once(self.source_query_ids_by_fact_id[fact.id], query_id)
            return
        self.facts_by_id[fact.id] = fact
        self.facts.append(fact)
        self.source_query_ids_by_fact_id[fact.id] = [query_id]


def _validate_plan_execution_identity(
    plan: NicheResearchPlan,
    execution: ResearchPlanExecutionResult,
) -> None:
    if execution.plan_id != plan.plan_id:
        raise ResearchPlanRelevanceIntegrityError("execution.plan_id does not match plan.plan_id")
    if execution.niche != plan.niche:
        raise ResearchPlanRelevanceIntegrityError("execution.niche does not match plan.niche")
    if execution.geography != plan.geography:
        raise ResearchPlanRelevanceIntegrityError("execution.geography does not match plan.geography")


def _group_facts_by_question(
    plan: NicheResearchPlan,
    execution: ResearchPlanExecutionResult,
    questions_by_id: dict[str, ResearchQuestion],
) -> dict[str, _QuestionFactGroup]:
    del plan
    groups: dict[str, _QuestionFactGroup] = {}
    for query_execution in execution.query_executions:
        question = questions_by_id.get(query_execution.question_id)
        if question is None:
            raise ResearchPlanRelevanceIntegrityError("query execution question_id is unknown")
        _validate_query_execution_attribution(query_execution, question)
        if not query_execution.result.facts:
            continue
        group = groups.setdefault(question.question_id, _QuestionFactGroup())
        for fact in query_execution.result.facts:
            group.add(fact=fact, query_id=query_execution.query_id)
    return groups


def _validate_query_execution_attribution(
    query_execution: PlanQueryExecution,
    question: ResearchQuestion,
) -> None:
    if query_execution.area != question.area:
        raise ResearchPlanRelevanceIntegrityError("query execution area does not match question area")
    query_ids = {query.query_id for query in question.search_queries}
    if query_execution.query_id not in query_ids:
        raise ResearchPlanRelevanceIntegrityError("query execution query_id does not belong to question")
    if query_execution.result.query_id != query_execution.query_id:
        raise ResearchPlanRelevanceIntegrityError("query execution result.query_id does not match query_id")


def _validate_decisions_for_batch(
    decisions: Sequence[FactRelevanceDecision],
    facts: Sequence[FactEvidenceRecord],
) -> list[FactRelevanceDecision]:
    decision_list = list(decisions)
    fact_ids = [fact.id for fact in facts]
    expected_fact_ids = set(fact_ids)
    if len(decision_list) != len(fact_ids):
        raise ResearchPlanRelevanceIntegrityError("relevance decision count does not match fact batch")

    decisions_by_fact_id: dict[str, FactRelevanceDecision] = {}
    for decision in decision_list:
        if decision.fact_id not in expected_fact_ids:
            raise ResearchPlanRelevanceIntegrityError("relevance decision contains unknown fact_id")
        if decision.fact_id in decisions_by_fact_id:
            raise ResearchPlanRelevanceIntegrityError("relevance decision contains duplicate fact_id")
        decisions_by_fact_id[decision.fact_id] = decision

    if set(decisions_by_fact_id) != expected_fact_ids:
        raise ResearchPlanRelevanceIntegrityError("relevance decision response omitted a fact_id")

    return [decisions_by_fact_id[fact_id] for fact_id in fact_ids]


def _build_result(
    *,
    plan: NicheResearchPlan,
    questions_with_facts: int,
    question_results: list[QuestionRelevanceResult],
    issues: list[ResearchPlanRelevanceIssue],
) -> ResearchPlanRelevanceResult:
    facts_evaluated = sum(len(result.assessments) for result in question_results)
    directly_relevant_count = sum(
        1
        for result in question_results
        for assessment in result.assessments
        if assessment.verdict is RelevanceVerdict.DIRECTLY_RELEVANT
    )
    supporting_context_count = sum(
        1
        for result in question_results
        for assessment in result.assessments
        if assessment.verdict is RelevanceVerdict.SUPPORTING_CONTEXT
    )
    not_relevant_count = sum(
        1
        for result in question_results
        for assessment in result.assessments
        if assessment.verdict is RelevanceVerdict.NOT_RELEVANT
    )
    return ResearchPlanRelevanceResult(
        plan_id=plan.plan_id,
        niche=plan.niche,
        geography=plan.geography,
        questions_available=len(plan.questions),
        questions_with_facts=questions_with_facts,
        questions_evaluated=sum(1 for result in question_results if result.complete),
        facts_evaluated=facts_evaluated,
        directly_relevant_count=directly_relevant_count,
        supporting_context_count=supporting_context_count,
        not_relevant_count=not_relevant_count,
        question_results=question_results,
        issues=issues,
    )


def _chunks(values: Sequence[FactEvidenceRecord], size: int) -> list[list[FactEvidenceRecord]]:
    return [list(values[index : index + size]) for index in range(0, len(values), size)]


def _append_once(values: list[str], value: str) -> None:
    if value not in values:
        values.append(value)


def _fact_payload(fact: FactEvidenceRecord) -> dict:
    return fact.model_dump(mode="json")
