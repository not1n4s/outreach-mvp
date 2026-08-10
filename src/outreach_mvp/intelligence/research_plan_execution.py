"""Bounded execution of a full deterministic niche research plan."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from outreach_mvp.intelligence.research_execution import (
    ResearchExecutionIntegrityError,
    ResearchExecutionSearchError,
    ResearchQueryExecutionResult,
    ResearchQueryExecutor,
)
from outreach_mvp.intelligence.research_plan import (
    MAX_QUERIES_PER_QUESTION,
    NicheResearchPlan,
    ResearchArea,
    ResearchQuestion,
    SearchQuery,
)
from outreach_mvp.models.evidence import FactEvidenceRecord


DEFAULT_MAX_PLAN_QUERIES = 11
MAX_PLAN_QUERIES_UPPER_BOUND = 22


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ResearchPlanExecutionLimits(_StrictModel):
    """Bound execution of a full NicheResearchPlan by query count."""

    max_queries: int = Field(default=DEFAULT_MAX_PLAN_QUERIES, ge=1, le=MAX_PLAN_QUERIES_UPPER_BOUND)


class ResearchPlanExecutionIssueKind(StrEnum):
    QUERY_SEARCH_FAILED = "QUERY_SEARCH_FAILED"


class ResearchPlanExecutionIssue(_StrictModel):
    """Sanitized recoverable issue from plan-level query scheduling."""

    area: ResearchArea
    question_id: str
    query_id: str
    kind: ResearchPlanExecutionIssueKind

    @field_validator("question_id", "query_id")
    @classmethod
    def required_strings_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("field must not be blank")
        return value


class PlanQueryExecution(_StrictModel):
    """One completed query execution with its plan attribution preserved."""

    area: ResearchArea
    question_id: str
    query_id: str
    pass_number: Literal[1, 2]
    result: ResearchQueryExecutionResult

    @field_validator("question_id", "query_id")
    @classmethod
    def required_strings_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("field must not be blank")
        return value

    @model_validator(mode="after")
    def result_query_id_must_match(self) -> PlanQueryExecution:
        if self.result.query_id != self.query_id:
            raise ValueError("result.query_id must match query_id")
        return self


class ResearchPlanExecutionResult(_StrictModel):
    """Bounded result of executing a planned set of research queries."""

    plan_id: str
    niche: str
    geography: str
    max_queries: int = Field(ge=1, le=MAX_PLAN_QUERIES_UPPER_BOUND)
    queries_available: int = Field(ge=0, le=MAX_PLAN_QUERIES_UPPER_BOUND)
    queries_attempted: int = Field(ge=0, le=MAX_PLAN_QUERIES_UPPER_BOUND)
    queries_completed: int = Field(ge=0, le=MAX_PLAN_QUERIES_UPPER_BOUND)
    query_executions: list[PlanQueryExecution] = Field(default_factory=list)
    issues: list[ResearchPlanExecutionIssue] = Field(default_factory=list)
    facts: list[FactEvidenceRecord] = Field(default_factory=list)
    areas_attempted: list[ResearchArea] = Field(default_factory=list)
    areas_with_facts: list[ResearchArea] = Field(default_factory=list)

    @field_validator("plan_id", "niche", "geography")
    @classmethod
    def required_strings_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("field must not be blank")
        return value

    @model_validator(mode="after")
    def counters_must_be_internally_consistent(self) -> ResearchPlanExecutionResult:
        if self.queries_completed > self.queries_attempted:
            raise ValueError("queries_completed must not exceed queries_attempted")
        if self.queries_attempted > self.queries_available:
            raise ValueError("queries_attempted must not exceed queries_available")
        if self.queries_attempted > self.max_queries:
            raise ValueError("queries_attempted must not exceed max_queries")
        if self.queries_completed != len(self.query_executions):
            raise ValueError("queries_completed must equal query_executions count")
        if self.queries_attempted != len(self.query_executions) + len(self.issues):
            raise ValueError("queries_attempted must equal completed executions plus issues")
        attempted_query_ids = [
            *(execution.query_id for execution in self.query_executions),
            *(issue.query_id for issue in self.issues),
        ]
        if len(set(attempted_query_ids)) != len(attempted_query_ids):
            raise ValueError("attempted query IDs must be unique")
        if len(self.areas_attempted) > self.queries_attempted:
            raise ValueError("areas_attempted count must not exceed queries_attempted")
        if len(self.areas_with_facts) > self.queries_completed:
            raise ValueError("areas_with_facts count must not exceed queries_completed")
        if len(set(self.areas_attempted)) != len(self.areas_attempted):
            raise ValueError("areas_attempted values must be unique")
        if len(set(self.areas_with_facts)) != len(self.areas_with_facts):
            raise ValueError("areas_with_facts values must be unique")
        if not set(self.areas_with_facts).issubset(set(self.areas_attempted)):
            raise ValueError("areas_with_facts must be a subset of areas_attempted")
        attempted_areas = {
            *(execution.area for execution in self.query_executions),
            *(issue.area for issue in self.issues),
        }
        if set(self.areas_attempted) != attempted_areas:
            raise ValueError("areas_attempted must match query execution and issue areas")
        expected_areas_with_facts: list[ResearchArea] = []
        for execution in self.query_executions:
            if execution.result.facts:
                _append_once(expected_areas_with_facts, execution.area)
        if self.areas_with_facts != expected_areas_with_facts:
            raise ValueError("areas_with_facts must match query executions with facts")
        expected_facts = _dedupe_execution_facts(self.query_executions)
        if [_fact_payload(fact) for fact in self.facts] != [_fact_payload(fact) for fact in expected_facts]:
            raise ValueError("facts must match deduplicated facts from query_executions")
        return self


class ResearchPlanExecutionError(Exception):
    """Base error for full-plan research execution failures."""


class ResearchPlanExecutionIntegrityError(ResearchPlanExecutionError):
    """Raised when plan execution violates internal deterministic invariants."""

    def __init__(self, message: str = "Research plan execution integrity failure") -> None:
        super().__init__(message)


class ResearchPlanExecutor(Protocol):
    def execute(self, plan: NicheResearchPlan) -> ResearchPlanExecutionResult:
        ...


class SequentialResearchPlanExecutor:
    """Execute a NicheResearchPlan through an injected one-query executor."""

    def __init__(
        self,
        *,
        query_executor: ResearchQueryExecutor,
        limits: ResearchPlanExecutionLimits | None = None,
    ) -> None:
        self._query_executor = query_executor
        self._limits = limits or ResearchPlanExecutionLimits()

    def execute(self, plan: NicheResearchPlan) -> ResearchPlanExecutionResult:
        state = _PlanExecutionState(plan=plan, max_queries=self._limits.max_queries)
        first_pass_zero_fact_questions: list[ResearchQuestion] = []

        for question in plan.questions:
            if state.budget_exhausted:
                break
            query = question.search_queries[0]
            had_facts = self._execute_query(
                state=state,
                question=question,
                query=query,
                pass_number=1,
            )
            if not had_facts and len(question.search_queries) >= MAX_QUERIES_PER_QUESTION:
                first_pass_zero_fact_questions.append(question)

        for question in first_pass_zero_fact_questions:
            if state.budget_exhausted:
                break
            query = question.search_queries[1]
            self._execute_query(
                state=state,
                question=question,
                query=query,
                pass_number=2,
            )

        return state.result()

    def _execute_query(
        self,
        *,
        state: _PlanExecutionState,
        question: ResearchQuestion,
        query: SearchQuery,
        pass_number: Literal[1, 2],
    ) -> bool:
        state.record_attempt(question.area)
        try:
            query_result = self._query_executor.execute(query)
        except ResearchExecutionSearchError:
            state.add_issue(
                ResearchPlanExecutionIssue(
                    area=question.area,
                    question_id=question.question_id,
                    query_id=query.query_id,
                    kind=ResearchPlanExecutionIssueKind.QUERY_SEARCH_FAILED,
                )
            )
            return False
        except ResearchExecutionIntegrityError as exc:
            raise ResearchPlanExecutionIntegrityError() from exc

        if query_result.query_id != query.query_id:
            raise ResearchPlanExecutionIntegrityError("Query executor returned a mismatched query_id")

        execution = PlanQueryExecution(
            area=question.area,
            question_id=question.question_id,
            query_id=query.query_id,
            pass_number=pass_number,
            result=query_result,
        )
        state.add_execution(execution)
        return bool(query_result.facts)


class _PlanExecutionState:
    def __init__(self, *, plan: NicheResearchPlan, max_queries: int) -> None:
        self.plan = plan
        self.max_queries = max_queries
        self.queries_available = sum(len(question.search_queries) for question in plan.questions)
        self.queries_attempted = 0
        self.query_executions: list[PlanQueryExecution] = []
        self.issues: list[ResearchPlanExecutionIssue] = []
        self._areas_attempted: list[ResearchArea] = []
        self._areas_with_facts: list[ResearchArea] = []
        self._facts: list[FactEvidenceRecord] = []
        self._facts_by_id: dict[str, FactEvidenceRecord] = {}

    @property
    def budget_exhausted(self) -> bool:
        return self.queries_attempted >= self.max_queries

    def record_attempt(self, area: ResearchArea) -> None:
        self.queries_attempted += 1
        _append_once(self._areas_attempted, area)

    def add_issue(self, issue: ResearchPlanExecutionIssue) -> None:
        self.issues.append(issue)

    def add_execution(self, execution: PlanQueryExecution) -> None:
        self.query_executions.append(execution)
        if execution.result.facts:
            _append_once(self._areas_with_facts, execution.area)
        for fact in execution.result.facts:
            self.add_fact(fact)

    def add_fact(self, fact: FactEvidenceRecord) -> None:
        existing = self._facts_by_id.get(fact.id)
        if existing is not None:
            if _fact_payload(existing) != _fact_payload(fact):
                raise ResearchPlanExecutionIntegrityError("Duplicate fact IDs must have identical payloads")
            return
        self._facts_by_id[fact.id] = fact
        self._facts.append(fact)

    def result(self) -> ResearchPlanExecutionResult:
        return ResearchPlanExecutionResult(
            plan_id=self.plan.plan_id,
            niche=self.plan.niche,
            geography=self.plan.geography,
            max_queries=self.max_queries,
            queries_available=self.queries_available,
            queries_attempted=self.queries_attempted,
            queries_completed=len(self.query_executions),
            query_executions=self.query_executions,
            issues=self.issues,
            facts=self._facts,
            areas_attempted=self._areas_attempted,
            areas_with_facts=self._areas_with_facts,
        )


def _append_once(values: list[ResearchArea], value: ResearchArea) -> None:
    if value not in values:
        values.append(value)


def _fact_payload(fact: FactEvidenceRecord) -> dict:
    return fact.model_dump(mode="json")


def _dedupe_execution_facts(executions: list[PlanQueryExecution]) -> list[FactEvidenceRecord]:
    facts: list[FactEvidenceRecord] = []
    facts_by_id: dict[str, FactEvidenceRecord] = {}
    for execution in executions:
        for fact in execution.result.facts:
            existing = facts_by_id.get(fact.id)
            if existing is not None:
                if _fact_payload(existing) != _fact_payload(fact):
                    raise ValueError("duplicate fact IDs must have identical payloads")
                continue
            facts_by_id[fact.id] = fact
            facts.append(fact)
    return facts
