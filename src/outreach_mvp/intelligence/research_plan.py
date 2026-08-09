"""Deterministic baseline research planning for Niche Intelligence."""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
import hashlib
import json
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from outreach_mvp.niche_intelligence.contract import (
    NicheIntelligenceRequest,
    normalize_service_names,
)


PLAN_ID_VERSION = "niche-research-plan-v1"
QUESTION_ID_VERSION = "niche-research-question-v1"
QUERY_ID_VERSION = "niche-search-query-v1"
PLAN_ID_PREFIX = "research_plan"
QUESTION_ID_PREFIX = "research_question"
QUERY_ID_PREFIX = "search_query"
ID_DIGEST_CHARS = 24
MAX_QUERY_LENGTH = 240
MAX_QUESTION_LENGTH = 500
MAX_QUERIES_PER_QUESTION = 2


class ResearchArea(StrEnum):
    INDUSTRY_BUSINESS_MODEL = "INDUSTRY_BUSINESS_MODEL"
    ECONOMICS = "ECONOMICS"
    CUSTOMER_ACQUISITION = "CUSTOMER_ACQUISITION"
    PAIN_POINTS = "PAIN_POINTS"
    BUYING_SIGNALS = "BUYING_SIGNALS"
    NEGATIVE_SIGNALS = "NEGATIVE_SIGNALS"
    TIMING_SIGNALS = "TIMING_SIGNALS"
    PROSPECT_PROFILES = "PROSPECT_PROFILES"
    REJECTION_CRITERIA = "REJECTION_CRITERIA"
    SERVICE_OPPORTUNITIES = "SERVICE_OPPORTUNITIES"
    SCORING_INPUTS = "SCORING_INPUTS"


REQUIRED_RESEARCH_AREAS: tuple[ResearchArea, ...] = (
    ResearchArea.INDUSTRY_BUSINESS_MODEL,
    ResearchArea.ECONOMICS,
    ResearchArea.CUSTOMER_ACQUISITION,
    ResearchArea.PAIN_POINTS,
    ResearchArea.BUYING_SIGNALS,
    ResearchArea.NEGATIVE_SIGNALS,
    ResearchArea.TIMING_SIGNALS,
    ResearchArea.PROSPECT_PROFILES,
    ResearchArea.REJECTION_CRITERIA,
    ResearchArea.SERVICE_OPPORTUNITIES,
    ResearchArea.SCORING_INPUTS,
)

RESEARCH_AREA_KNOWLEDGE_PACK_MAPPING: dict[ResearchArea, tuple[str, ...]] = {
    ResearchArea.INDUSTRY_BUSINESS_MODEL: ("business_model",),
    ResearchArea.ECONOMICS: ("industry_economics",),
    ResearchArea.CUSTOMER_ACQUISITION: ("customer_acquisition",),
    ResearchArea.PAIN_POINTS: ("common_pain_points",),
    ResearchArea.BUYING_SIGNALS: ("buying_signals",),
    ResearchArea.NEGATIVE_SIGNALS: ("negative_signals",),
    ResearchArea.TIMING_SIGNALS: ("timing_signals",),
    ResearchArea.PROSPECT_PROFILES: ("prospect_profiles",),
    ResearchArea.REJECTION_CRITERIA: ("prospect_profiles.reject",),
    ResearchArea.SERVICE_OPPORTUNITIES: ("service_opportunities",),
    ResearchArea.SCORING_INPUTS: ("scoring_model",),
}


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchQuery(_StrictModel):
    query_id: str = Field(max_length=96)
    query: str = Field(max_length=MAX_QUERY_LENGTH)

    @field_validator("query_id", "query")
    @classmethod
    def required_strings_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("field must not be blank")
        return _normalize_inline_whitespace(value)


class ResearchQuestion(_StrictModel):
    question_id: str = Field(max_length=96)
    area: ResearchArea
    question: str = Field(max_length=MAX_QUESTION_LENGTH)
    search_queries: list[SearchQuery] = Field(
        min_length=1,
        max_length=MAX_QUERIES_PER_QUESTION,
    )

    @field_validator("question_id", "question")
    @classmethod
    def required_strings_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("field must not be blank")
        return _normalize_inline_whitespace(value)

    @field_validator("question")
    @classmethod
    def question_must_be_phrased_as_question(cls, value: str) -> str:
        if not value.endswith("?"):
            raise ValueError("question must end with a question mark")
        return value

    @model_validator(mode="after")
    def query_texts_must_be_unique(self) -> ResearchQuestion:
        normalized_queries = [_normalize_query_identity(query.query) for query in self.search_queries]
        if len(set(normalized_queries)) != len(normalized_queries):
            raise ValueError("duplicate query text within research question")
        return self


class NicheResearchPlan(_StrictModel):
    plan_id: str = Field(max_length=96)
    niche: str
    geography: str
    available_services: list[str] = Field(min_length=1)
    questions: list[ResearchQuestion] = Field(min_length=len(REQUIRED_RESEARCH_AREAS))

    @field_validator("plan_id", "niche", "geography")
    @classmethod
    def required_strings_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("field must not be blank")
        return _normalize_inline_whitespace(value)

    @field_validator("available_services")
    @classmethod
    def services_must_be_nonblank_and_unique(cls, value: list[str]) -> list[str]:
        normalized = [_normalize_inline_whitespace(service) for service in value]
        if any(not service for service in normalized):
            raise ValueError("available_services values must not be blank")
        normalized_identity = normalize_service_names(normalized)
        if len(set(normalized_identity)) != len(normalized_identity):
            raise ValueError("available_services values must be unique")
        return normalized

    @model_validator(mode="after")
    def validate_plan_integrity(self) -> NicheResearchPlan:
        _ensure_unique_values(
            (question.question_id for question in self.questions),
            "question IDs",
        )
        _ensure_unique_values(
            (
                query.query_id
                for question in self.questions
                for query in question.search_queries
            ),
            "query IDs",
        )

        areas = [question.area for question in self.questions]
        duplicates = sorted({area.value for area in areas if areas.count(area) > 1})
        if duplicates:
            raise ValueError(f"duplicate research areas: {duplicates}")

        missing = [area.value for area in REQUIRED_RESEARCH_AREAS if area not in areas]
        if missing:
            raise ValueError(f"missing required research areas: {missing}")

        extra = [area.value for area in areas if area not in REQUIRED_RESEARCH_AREAS]
        if extra:
            raise ValueError(f"unexpected research areas: {extra}")
        return self


class ResearchPlanner(Protocol):
    def plan(self, request: NicheIntelligenceRequest) -> NicheResearchPlan:
        ...


class BaselineResearchPlanner:
    """Deterministic baseline planner covering each Niche Pack research area."""

    def plan(self, request: NicheIntelligenceRequest) -> NicheResearchPlan:
        normalized_services = list(normalize_service_names(request.available_services))
        plan_identity = request_identity(
            niche=request.niche,
            geography=request.geography,
            available_services=normalized_services,
        )
        plan_id = plan_id_for(plan_identity=plan_identity)
        return NicheResearchPlan(
            plan_id=plan_id,
            niche=request.niche,
            geography=request.geography,
            available_services=normalized_services,
            questions=[
                _build_question(
                    plan_identity=plan_identity,
                    area=area,
                    niche=request.niche,
                    geography=request.geography,
                    available_services=normalized_services,
                )
                for area in REQUIRED_RESEARCH_AREAS
            ],
        )


def request_identity(
    *,
    niche: str,
    geography: str,
    available_services: list[str] | tuple[str, ...],
) -> list[object]:
    return [
        PLAN_ID_VERSION,
        _normalize_inline_whitespace(niche),
        _normalize_inline_whitespace(geography),
        list(available_services),
    ]


def plan_id_for(*, plan_identity: list[object]) -> str:
    return _hashed_id(PLAN_ID_PREFIX, plan_identity)


def question_id_for(
    *,
    plan_identity: list[object],
    area: ResearchArea,
    question: str,
) -> str:
    return _hashed_id(
        QUESTION_ID_PREFIX,
        [QUESTION_ID_VERSION, plan_identity, area.value, question],
    )


def query_id_for(
    *,
    question_id: str,
    query: str,
) -> str:
    return _hashed_id(QUERY_ID_PREFIX, [QUERY_ID_VERSION, question_id, query])


def _build_question(
    *,
    plan_identity: list[object],
    area: ResearchArea,
    niche: str,
    geography: str,
    available_services: list[str],
) -> ResearchQuestion:
    question_text = _question_text(area, niche, geography, available_services)
    question_id = question_id_for(
        plan_identity=plan_identity,
        area=area,
        question=question_text,
    )
    queries = [
        SearchQuery(
            query_id=query_id_for(question_id=question_id, query=query_text),
            query=query_text,
        )
        for query_text in _query_texts(area, niche, geography, available_services)
    ]
    return ResearchQuestion(
        question_id=question_id,
        area=area,
        question=question_text,
        search_queries=queries,
    )


def _question_text(
    area: ResearchArea,
    niche: str,
    geography: str,
    available_services: list[str],
) -> str:
    services = _services_phrase(available_services)
    by_area = {
        ResearchArea.INDUSTRY_BUSINESS_MODEL: (
            f"What business models, revenue streams, and operating patterns are common for {niche} in {geography}?"
        ),
        ResearchArea.ECONOMICS: (
            f"What pricing, cost, margin, seasonality, and recurring-revenue patterns are reported for {niche} in {geography}?"
        ),
        ResearchArea.CUSTOMER_ACQUISITION: (
            f"How do {niche} in {geography} typically acquire customers across paid, organic, referral, and local channels?"
        ),
        ResearchArea.PAIN_POINTS: (
            f"What operational, marketing, sales, staffing, technology, or customer-acquisition problems are reported by {niche}?"
        ),
        ResearchArea.BUYING_SIGNALS: (
            f"What observable characteristics suggest a {niche} business may benefit from the available services?"
        ),
        ResearchArea.NEGATIVE_SIGNALS: (
            f"What observable characteristics suggest low fit, low willingness to buy, or weak service opportunity among {niche}?"
        ),
        ResearchArea.TIMING_SIGNALS: (
            f"What events or conditions create stronger timing for offering services to {niche}?"
        ),
        ResearchArea.PROSPECT_PROFILES: (
            f"What characteristics distinguish healthy high-value, healthy mid-value, struggling-but-viable, weak, and reject prospects among {niche} in {geography}?"
        ),
        ResearchArea.REJECTION_CRITERIA: (
            f"What observable conditions should cause a {niche} prospect in {geography} to be excluded from outreach?"
        ),
        ResearchArea.SERVICE_OPPORTUNITIES: (
            f"What recurring problems among {niche} in {geography} could plausibly be addressed by the available services: {services}?"
        ),
        ResearchArea.SCORING_INPUTS: (
            f"What observable signals should contribute to prioritizing one {niche} prospect over another for outreach?"
        ),
    }
    return by_area[area]


def _query_texts(
    area: ResearchArea,
    niche: str,
    geography: str,
    available_services: list[str],
) -> tuple[str, ...]:
    services = _services_phrase(available_services)
    by_area = {
        ResearchArea.INDUSTRY_BUSINESS_MODEL: (
            f"{niche} {geography} business model revenue streams operations",
            f"{niche} business model revenue services",
        ),
        ResearchArea.ECONOMICS: (
            f"{niche} {geography} pricing costs margins seasonality",
            f"{niche} economics pricing recurring revenue",
        ),
        ResearchArea.CUSTOMER_ACQUISITION: (
            f"{niche} {geography} customer acquisition marketing channels",
            f"{niche} local marketing referral paid organic channels",
        ),
        ResearchArea.PAIN_POINTS: (
            f"{niche} operational marketing sales staffing technology problems",
            f"{niche} customer acquisition service delivery challenges",
        ),
        ResearchArea.BUYING_SIGNALS: (
            f"{niche} buying signals growth marketing technology needs",
            f"{niche} observable indicators service opportunity",
        ),
        ResearchArea.NEGATIVE_SIGNALS: (
            f"{niche} low fit warning signs limited service opportunity",
            f"{niche} business closure inactivity weak demand indicators",
        ),
        ResearchArea.TIMING_SIGNALS: (
            f"{niche} timing triggers seasonal demand expansion hiring",
            f"{niche} events conditions marketing service timing",
        ),
        ResearchArea.PROSPECT_PROFILES: (
            f"{niche} {geography} high value prospect profile struggling viable",
            f"{niche} healthy business weak prospect reject criteria",
        ),
        ResearchArea.REJECTION_CRITERIA: (
            f"{niche} {geography} exclude outreach closed irrelevant inactive",
            f"{niche} disqualification criteria prospecting",
        ),
        ResearchArea.SERVICE_OPPORTUNITIES: (
            f"{niche} {geography} problems services {services}",
            f"{niche} service opportunities {services}",
        ),
        ResearchArea.SCORING_INPUTS: (
            f"{niche} prospect scoring signals priority outreach",
            f"{niche} qualification criteria commercial value fit timing",
        ),
    }
    return tuple(_bounded_query(query) for query in by_area[area])


def _services_phrase(available_services: list[str]) -> str:
    return ", ".join(available_services)


def _bounded_query(value: str) -> str:
    normalized = _normalize_inline_whitespace(value)
    if len(normalized) <= MAX_QUERY_LENGTH:
        return normalized
    return normalized[:MAX_QUERY_LENGTH].rsplit(" ", 1)[0]


def _hashed_id(prefix: str, material: list[object]) -> str:
    encoded = json.dumps(
        material,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"{prefix}_{hashlib.sha256(encoded).hexdigest()[:ID_DIGEST_CHARS]}"


def _ensure_unique_values(values: Iterable[str], label: str) -> None:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    if duplicates:
        raise ValueError(f"duplicate {label}: {sorted(duplicates)}")


def _normalize_inline_whitespace(value: str) -> str:
    return " ".join(value.split())


def _normalize_query_identity(value: str) -> str:
    return _normalize_inline_whitespace(value).casefold()
