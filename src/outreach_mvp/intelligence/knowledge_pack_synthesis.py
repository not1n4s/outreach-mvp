"""Deterministic assembly of FACT-backed Niche Knowledge Packs."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from enum import StrEnum
import hashlib
import json
import re
from typing import Annotated, Protocol

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from pydantic import StringConstraints

from outreach_mvp.intelligence.core_synthesis import (
    CoreFindingSection,
    CoreFindingSynthesisContext,
    CoreFindingSynthesisResult,
    CoreFindingSynthesisStatus,
    CoreFindingSynthesizer,
    CoreSynthesisError,
    research_area_for_core_section,
)
from outreach_mvp.intelligence.relevance import RelevanceVerdict
from outreach_mvp.intelligence.research_plan import NicheResearchPlan, ResearchArea
from outreach_mvp.intelligence.research_plan_relevance import (
    QuestionFactRelevance,
    QuestionRelevanceResult,
    ResearchPlanRelevanceResult,
)
from outreach_mvp.models.evidence import FactEvidenceRecord
from outreach_mvp.models.niche_pack import (
    CommercialRelevance,
    NicheKnowledgePack,
    PainPoint,
    Priority,
    ProspectProfile,
    ProspectProfiles,
    ResearchQuestion as PackResearchQuestion,
    ScoringDimension,
    ScoringModel,
    ServiceOpportunity,
    ServiceTargetProfile,
    Signal,
)
from outreach_mvp.niche_intelligence.contract import normalize_service_name, normalize_service_names


PACK_SCHEMA_VERSION = "0.1"
DEFAULT_MAX_PACK_FACTS_PER_SECTION = 8
MAX_PACK_FACTS_PER_SECTION_UPPER_BOUND = 20
DEFAULT_MAX_PAIN_POINTS = 6
DEFAULT_MAX_SIGNALS_PER_CATEGORY = 6
DEFAULT_MAX_SERVICE_OPPORTUNITIES = 6
DEFAULT_MAX_SCORING_DIMENSIONS = 6
MAX_PACK_ITEMS_UPPER_BOUND = 8
MAX_PACK_TEXT_CHARS = 500
PACK_ID_DIGEST_CHARS = 24
SCORING_WEIGHT_QUANTUM = Decimal("0.000001")
SCORING_WEIGHT_TOTAL = Decimal("100.000000")
PAIN_POINT_ID_PREFIX = "pain"
SIGNAL_ID_PREFIX = "signal"
SERVICE_OPPORTUNITY_ID_PREFIX = "service_opportunity"
SCORING_DIMENSION_ID_PREFIX = "scoring_dimension"
PAIN_POINT_ID_VERSION = "pain-point-v1"
SIGNAL_ID_VERSION = "signal-v1"
SERVICE_OPPORTUNITY_ID_VERSION = "service-opportunity-v1"
SCORING_DIMENSION_ID_VERSION = "scoring-dimension-v1"


NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, pattern=r"\S")]


class KnowledgePackSynthesisStatus(StrEnum):
    COMPLETE = "COMPLETE"
    INCOMPLETE_RESEARCH = "INCOMPLETE_RESEARCH"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    SYNTHESIS_FAILED = "SYNTHESIS_FAILED"


class KnowledgePackSynthesisIssueKind(StrEnum):
    INCOMPLETE_RESEARCH = "INCOMPLETE_RESEARCH"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    CORE_SYNTHESIS_FAILED = "CORE_SYNTHESIS_FAILED"
    HETEROGENEOUS_SYNTHESIS_FAILED = "HETEROGENEOUS_SYNTHESIS_FAILED"


class SignalCategory(StrEnum):
    BUYING = "BUYING"
    NEGATIVE = "NEGATIVE"
    TIMING = "TIMING"


SIGNAL_CATEGORY_TO_AREA: dict[SignalCategory, ResearchArea] = {
    SignalCategory.BUYING: ResearchArea.BUYING_SIGNALS,
    SignalCategory.NEGATIVE: ResearchArea.NEGATIVE_SIGNALS,
    SignalCategory.TIMING: ResearchArea.TIMING_SIGNALS,
}


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class KnowledgePackSynthesisLimits(_StrictModel):
    max_facts_per_section: int = Field(
        default=DEFAULT_MAX_PACK_FACTS_PER_SECTION,
        ge=1,
        le=MAX_PACK_FACTS_PER_SECTION_UPPER_BOUND,
    )
    max_pain_points: int = Field(default=DEFAULT_MAX_PAIN_POINTS, ge=1, le=MAX_PACK_ITEMS_UPPER_BOUND)
    max_signals_per_category: int = Field(
        default=DEFAULT_MAX_SIGNALS_PER_CATEGORY,
        ge=1,
        le=MAX_PACK_ITEMS_UPPER_BOUND,
    )
    max_service_opportunities: int = Field(
        default=DEFAULT_MAX_SERVICE_OPPORTUNITIES,
        ge=1,
        le=MAX_PACK_ITEMS_UPPER_BOUND,
    )
    max_scoring_dimensions: int = Field(
        default=DEFAULT_MAX_SCORING_DIMENSIONS,
        ge=1,
        le=MAX_PACK_ITEMS_UPPER_BOUND,
    )


class KnowledgePackSynthesisIssue(_StrictModel):
    area: ResearchArea | None = None
    kind: KnowledgePackSynthesisIssueKind
    message: NonEmptyStr


class KnowledgePackSynthesisResult(_StrictModel):
    plan_id: NonEmptyStr
    niche: NonEmptyStr
    geography: NonEmptyStr
    status: KnowledgePackSynthesisStatus
    pack: NicheKnowledgePack | None = None
    incomplete_areas: list[ResearchArea] = Field(default_factory=list)
    insufficient_evidence_areas: list[ResearchArea] = Field(default_factory=list)
    issues: list[KnowledgePackSynthesisIssue] = Field(default_factory=list)

    @field_validator("incomplete_areas", "insufficient_evidence_areas")
    @classmethod
    def areas_must_be_unique(cls, value: list[ResearchArea]) -> list[ResearchArea]:
        if len(set(value)) != len(value):
            raise ValueError("areas must be unique")
        return value

    @model_validator(mode="after")
    def result_status_must_match_pack(self) -> KnowledgePackSynthesisResult:
        if self.status is KnowledgePackSynthesisStatus.COMPLETE and self.pack is None:
            raise ValueError("complete synthesis result requires pack")
        if self.status is not KnowledgePackSynthesisStatus.COMPLETE and self.pack is not None:
            raise ValueError("non-complete synthesis result must not include pack")
        return self


class KnowledgePackSynthesisError(Exception):
    """Base error for Knowledge Pack synthesis."""


class KnowledgePackSynthesisIntegrityError(KnowledgePackSynthesisError):
    """Raised for fatal cross-object identity or invariant failures."""


class KnowledgePackSynthesisInputError(KnowledgePackSynthesisError, ValueError):
    """Raised for invalid caller input or configuration."""


class KnowledgePackSynthesisResponseError(KnowledgePackSynthesisError):
    """Raised for malformed provider synthesis output."""


@dataclass(frozen=True)
class AreaSynthesisInput:
    area: ResearchArea
    question_id: str
    question: str
    complete: bool
    eligible_assessments: tuple[QuestionFactRelevance, ...]
    direct_assessments: tuple[QuestionFactRelevance, ...]
    supporting_context_assessments: tuple[QuestionFactRelevance, ...]

    @property
    def direct_fact_ids(self) -> list[str]:
        return [assessment.fact.id for assessment in self.direct_assessments]

    @property
    def supporting_context_fact_ids(self) -> list[str]:
        return [assessment.fact.id for assessment in self.supporting_context_assessments]

    @property
    def needs_model(self) -> bool:
        return self.complete and bool(self.direct_assessments)


class HeterogeneousPackSectionSynthesizer(Protocol):
    def synthesize_pains_and_signals(
        self,
        *,
        context: PackSynthesisContext,
        pain_points: AreaSynthesisInput,
        buying_signals: AreaSynthesisInput,
        negative_signals: AreaSynthesisInput,
        timing_signals: AreaSynthesisInput,
    ) -> PainSignalSynthesisResult:
        ...

    def synthesize_service_opportunities(
        self,
        *,
        context: PackSynthesisContext,
        service_opportunities: AreaSynthesisInput,
        pain_points: Sequence[PainPoint],
    ) -> list[ServiceOpportunity]:
        ...

    def synthesize_prospect_profiles(
        self,
        *,
        context: PackSynthesisContext,
        prospect_profiles: AreaSynthesisInput,
        rejection_criteria: AreaSynthesisInput,
        buying_signals: Sequence[Signal],
        negative_signals: Sequence[Signal],
        timing_signals: Sequence[Signal],
        service_opportunities: Sequence[ServiceOpportunity],
    ) -> ProspectProfiles:
        ...

    def synthesize_scoring_model(
        self,
        *,
        context: PackSynthesisContext,
        scoring_inputs: AreaSynthesisInput,
    ) -> ScoringModel:
        ...


class KnowledgePackSynthesizer(Protocol):
    def synthesize(
        self,
        plan: NicheResearchPlan,
        relevance: ResearchPlanRelevanceResult,
    ) -> KnowledgePackSynthesisResult:
        ...


class PackSynthesisContext(_StrictModel):
    plan_id: NonEmptyStr
    niche: NonEmptyStr
    geography: NonEmptyStr
    available_services: list[NonEmptyStr] = Field(min_length=1)

    @field_validator("available_services")
    @classmethod
    def available_services_must_be_unique(cls, value: list[str]) -> list[str]:
        normalized = normalize_service_names(list(value))
        if len(set(normalized)) != len(normalized):
            raise ValueError("available_services values must be unique")
        return list(value)


class PainSignalSynthesisResult(_StrictModel):
    pain_points: list[PainPoint]
    buying_signals: list[Signal]
    negative_signals: list[Signal]
    timing_signals: list[Signal]


class _RawPainPoint(_StrictModel):
    name: str = Field(max_length=MAX_PACK_TEXT_CHARS)
    description: str = Field(max_length=MAX_PACK_TEXT_CHARS)
    commercial_relevance: CommercialRelevance
    supporting_fact_keys: list[NonEmptyStr] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("name", "description")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        return _nonblank_text(value)

    @field_validator("supporting_fact_keys")
    @classmethod
    def keys_must_be_unique(cls, value: list[str]) -> list[str]:
        _ensure_unique_values(value, "supporting_fact_keys")
        return value


class _RawSignal(_StrictModel):
    name: str = Field(max_length=MAX_PACK_TEXT_CHARS)
    description: str = Field(max_length=MAX_PACK_TEXT_CHARS)
    supporting_fact_keys: list[NonEmptyStr] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("name", "description")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        return _nonblank_text(value)

    @field_validator("supporting_fact_keys")
    @classmethod
    def keys_must_be_unique(cls, value: list[str]) -> list[str]:
        _ensure_unique_values(value, "supporting_fact_keys")
        return value


class _RawPainSignalResponse(_StrictModel):
    pain_points: list[_RawPainPoint] = Field(default_factory=list, max_length=DEFAULT_MAX_PAIN_POINTS)
    buying_signals: list[_RawSignal] = Field(default_factory=list, max_length=DEFAULT_MAX_SIGNALS_PER_CATEGORY)
    negative_signals: list[_RawSignal] = Field(default_factory=list, max_length=DEFAULT_MAX_SIGNALS_PER_CATEGORY)
    timing_signals: list[_RawSignal] = Field(default_factory=list, max_length=DEFAULT_MAX_SIGNALS_PER_CATEGORY)


class _RawServiceOpportunity(_StrictModel):
    service_key: NonEmptyStr
    problem_keys: list[NonEmptyStr] = Field(min_length=1)
    target_profiles: list[ServiceTargetProfile] = Field(min_length=1)
    rationale: str = Field(max_length=MAX_PACK_TEXT_CHARS)
    supporting_fact_keys: list[NonEmptyStr] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("rationale")
    @classmethod
    def rationale_must_not_be_blank(cls, value: str) -> str:
        return _nonblank_text(value)

    @field_validator("problem_keys", "supporting_fact_keys", "target_profiles")
    @classmethod
    def list_values_must_be_unique(cls, value: list) -> list:
        _ensure_unique_values([str(item) for item in value], "list values")
        return value


class _RawServiceOpportunityResponse(_StrictModel):
    service_opportunities: list[_RawServiceOpportunity] = Field(
        default_factory=list,
        max_length=DEFAULT_MAX_SERVICE_OPPORTUNITIES,
    )


class _RawProspectProfile(_StrictModel):
    description: str = Field(max_length=MAX_PACK_TEXT_CHARS)
    qualifying_signal_keys: list[NonEmptyStr] = Field(default_factory=list)
    disqualifying_signal_keys: list[NonEmptyStr] = Field(default_factory=list)
    recommended_service_opportunity_keys: list[NonEmptyStr] = Field(default_factory=list)
    supporting_fact_keys: list[NonEmptyStr] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("description")
    @classmethod
    def description_must_not_be_blank(cls, value: str) -> str:
        return _nonblank_text(value)

    @field_validator(
        "qualifying_signal_keys",
        "disqualifying_signal_keys",
        "recommended_service_opportunity_keys",
        "supporting_fact_keys",
    )
    @classmethod
    def key_lists_must_be_unique(cls, value: list[str]) -> list[str]:
        _ensure_unique_values(value, "profile key list")
        return value


class _RawProspectProfilesResponse(_StrictModel):
    healthy_high_value: _RawProspectProfile
    healthy_mid_value: _RawProspectProfile
    struggling_viable: _RawProspectProfile
    reject: _RawProspectProfile


class _RawScoringDimension(_StrictModel):
    name: str = Field(max_length=MAX_PACK_TEXT_CHARS)
    description: str = Field(max_length=MAX_PACK_TEXT_CHARS)
    weight: float = Field(gt=0.0, le=100.0)
    supporting_fact_keys: list[NonEmptyStr] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("name", "description")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        return _nonblank_text(value)

    @field_validator("supporting_fact_keys")
    @classmethod
    def keys_must_be_unique(cls, value: list[str]) -> list[str]:
        _ensure_unique_values(value, "supporting_fact_keys")
        return value


class _RawScoringResponse(_StrictModel):
    dimensions: list[_RawScoringDimension] = Field(min_length=1, max_length=DEFAULT_MAX_SCORING_DIMENSIONS)


class SequentialKnowledgePackSynthesizer:
    """Sequential bounded pack synthesis using injected provider-neutral synthesizers."""

    def __init__(
        self,
        *,
        core_synthesizer: CoreFindingSynthesizer,
        heterogeneous_synthesizer: HeterogeneousPackSectionSynthesizer,
        clock: Callable[[], datetime],
        limits: KnowledgePackSynthesisLimits | None = None,
        schema_version: str = PACK_SCHEMA_VERSION,
    ) -> None:
        if not schema_version or not schema_version.strip():
            raise KnowledgePackSynthesisInputError("schema_version must not be blank")
        self._core_synthesizer = core_synthesizer
        self._heterogeneous_synthesizer = heterogeneous_synthesizer
        self._clock = clock
        self._limits = limits or KnowledgePackSynthesisLimits()
        self._schema_version = schema_version

    def synthesize(
        self,
        plan: NicheResearchPlan,
        relevance: ResearchPlanRelevanceResult,
    ) -> KnowledgePackSynthesisResult:
        _validate_plan_relevance_identity(plan, relevance)
        context = PackSynthesisContext(
            plan_id=plan.plan_id,
            niche=plan.niche,
            geography=plan.geography,
            available_services=plan.available_services,
        )
        question_results = _question_results_by_area(plan, relevance)
        inputs = {
            area: area_synthesis_input(question_results[area], self._limits.max_facts_per_section)
            for area in ResearchArea
        }

        incomplete = [area for area, item in inputs.items() if not item.complete]
        if incomplete:
            return self._non_complete_result(
                context,
                KnowledgePackSynthesisStatus.INCOMPLETE_RESEARCH,
                incomplete_areas=incomplete,
                insufficient_evidence_areas=[],
                issue_kind=KnowledgePackSynthesisIssueKind.INCOMPLETE_RESEARCH,
                message="Required research relevance is incomplete.",
            )

        insufficient = [area for area, item in inputs.items() if not item.direct_assessments]
        if insufficient:
            return self._non_complete_result(
                context,
                KnowledgePackSynthesisStatus.INSUFFICIENT_EVIDENCE,
                incomplete_areas=[],
                insufficient_evidence_areas=insufficient,
                issue_kind=KnowledgePackSynthesisIssueKind.INSUFFICIENT_EVIDENCE,
                message="Required research area has no directly relevant FACT evidence.",
            )

        try:
            business_model = self._synthesize_core(
                context,
                CoreFindingSection.BUSINESS_MODEL,
                inputs[ResearchArea.INDUSTRY_BUSINESS_MODEL],
            )
            industry_economics = self._synthesize_core(
                context,
                CoreFindingSection.INDUSTRY_ECONOMICS,
                inputs[ResearchArea.ECONOMICS],
            )
            customer_acquisition = self._synthesize_core(
                context,
                CoreFindingSection.CUSTOMER_ACQUISITION,
                inputs[ResearchArea.CUSTOMER_ACQUISITION],
            )

            pain_signal = self._heterogeneous_synthesizer.synthesize_pains_and_signals(
                context=context,
                pain_points=inputs[ResearchArea.PAIN_POINTS],
                buying_signals=inputs[ResearchArea.BUYING_SIGNALS],
                negative_signals=inputs[ResearchArea.NEGATIVE_SIGNALS],
                timing_signals=inputs[ResearchArea.TIMING_SIGNALS],
            )
            if not pain_signal.pain_points:
                return self._non_complete_result(
                    context,
                    KnowledgePackSynthesisStatus.INSUFFICIENT_EVIDENCE,
                    incomplete_areas=[],
                    insufficient_evidence_areas=[ResearchArea.PAIN_POINTS],
                    issue_kind=KnowledgePackSynthesisIssueKind.INSUFFICIENT_EVIDENCE,
                    message="Required evidence-backed content was not available for Knowledge Pack assembly.",
                )
            service_opportunities = self._heterogeneous_synthesizer.synthesize_service_opportunities(
                context=context,
                service_opportunities=inputs[ResearchArea.SERVICE_OPPORTUNITIES],
                pain_points=pain_signal.pain_points,
            )
            if not service_opportunities:
                return self._non_complete_result(
                    context,
                    KnowledgePackSynthesisStatus.INSUFFICIENT_EVIDENCE,
                    incomplete_areas=[],
                    insufficient_evidence_areas=[ResearchArea.SERVICE_OPPORTUNITIES],
                    issue_kind=KnowledgePackSynthesisIssueKind.INSUFFICIENT_EVIDENCE,
                    message="Required evidence-backed content was not available for Knowledge Pack assembly.",
                )
            prospect_profiles = self._heterogeneous_synthesizer.synthesize_prospect_profiles(
                context=context,
                prospect_profiles=inputs[ResearchArea.PROSPECT_PROFILES],
                rejection_criteria=inputs[ResearchArea.REJECTION_CRITERIA],
                buying_signals=pain_signal.buying_signals,
                negative_signals=pain_signal.negative_signals,
                timing_signals=pain_signal.timing_signals,
                service_opportunities=service_opportunities,
            )
            scoring_model = self._heterogeneous_synthesizer.synthesize_scoring_model(
                context=context,
                scoring_inputs=inputs[ResearchArea.SCORING_INPUTS],
            )
        except KnowledgePackSynthesisInputError:
            raise
        except KnowledgePackSynthesisIntegrityError:
            raise
        except KnowledgePackSynthesisResponseError:
            return self._non_complete_result(
                context,
                KnowledgePackSynthesisStatus.SYNTHESIS_FAILED,
                incomplete_areas=[],
                insufficient_evidence_areas=[],
                issue_kind=KnowledgePackSynthesisIssueKind.HETEROGENEOUS_SYNTHESIS_FAILED,
                message="Knowledge Pack section synthesis failed.",
            )
        except CoreSynthesisError:
            return self._non_complete_result(
                context,
                KnowledgePackSynthesisStatus.SYNTHESIS_FAILED,
                incomplete_areas=[],
                insufficient_evidence_areas=[],
                issue_kind=KnowledgePackSynthesisIssueKind.CORE_SYNTHESIS_FAILED,
                message="Core finding synthesis failed.",
            )

        _validate_service_names_against_available(service_opportunities, context.available_services)
        _validate_profile_references_before_pack(
            prospect_profiles,
            [*pain_signal.buying_signals, *pain_signal.negative_signals, *pain_signal.timing_signals],
            service_opportunities,
        )
        _validate_service_problem_references_before_pack(service_opportunities, pain_signal.pain_points)

        source_evidence = assemble_source_evidence(
            [
                business_model,
                industry_economics,
                customer_acquisition,
                pain_signal.pain_points,
                pain_signal.buying_signals,
                pain_signal.negative_signals,
                pain_signal.timing_signals,
                service_opportunities,
                _profile_list(prospect_profiles),
                scoring_model.dimensions,
            ],
            inputs,
        )
        if not source_evidence:
            return self._non_complete_result(
                context,
                KnowledgePackSynthesisStatus.INSUFFICIENT_EVIDENCE,
                incomplete_areas=[],
                insufficient_evidence_areas=list(ResearchArea),
                issue_kind=KnowledgePackSynthesisIssueKind.INSUFFICIENT_EVIDENCE,
                message="No cited canonical FACT evidence is available for the final pack.",
            )

        generated_at = self._clock()
        if generated_at.tzinfo is None or generated_at.tzinfo.utcoffset(generated_at) is None:
            raise KnowledgePackSynthesisInputError("clock must return a timezone-aware datetime")

        pack = NicheKnowledgePack(
            schema_version=self._schema_version,
            niche=context.niche,
            geography=context.geography,
            available_services=context.available_services,
            generated_at=generated_at,
            business_model=business_model,
            industry_economics=industry_economics,
            customer_acquisition=customer_acquisition,
            common_pain_points=pain_signal.pain_points,
            buying_signals=pain_signal.buying_signals,
            negative_signals=pain_signal.negative_signals,
            timing_signals=pain_signal.timing_signals,
            prospect_profiles=prospect_profiles,
            service_opportunities=service_opportunities,
            scoring_model=scoring_model,
            research_questions=pack_research_questions_from_plan(plan),
            source_evidence=source_evidence,
            confidence=pack_confidence(
                business_model=business_model,
                industry_economics=industry_economics,
                customer_acquisition=customer_acquisition,
                common_pain_points=pain_signal.pain_points,
                buying_signals=pain_signal.buying_signals,
                negative_signals=pain_signal.negative_signals,
                timing_signals=pain_signal.timing_signals,
                prospect_profiles=prospect_profiles,
                service_opportunities=service_opportunities,
                scoring_model=scoring_model,
                section_coverage=1.0,
            ),
        )
        _validate_fact_only_source_evidence(pack.source_evidence)
        return KnowledgePackSynthesisResult(
            plan_id=context.plan_id,
            niche=context.niche,
            geography=context.geography,
            status=KnowledgePackSynthesisStatus.COMPLETE,
            pack=pack,
            incomplete_areas=[],
            insufficient_evidence_areas=[],
            issues=[],
        )

    def _synthesize_core(
        self,
        pack_context: PackSynthesisContext,
        section: CoreFindingSection,
        area_input: AreaSynthesisInput,
    ):
        result = self._core_synthesizer.synthesize(
            CoreFindingSynthesisContext(
                niche=pack_context.niche,
                geography=pack_context.geography,
                section=section,
                area=research_area_for_core_section(section),
                question_id=area_input.question_id,
                question=area_input.question,
                research_complete=area_input.complete,
            ),
            area_input.eligible_assessments,
        )
        if result.status is CoreFindingSynthesisStatus.INCOMPLETE_RESEARCH:
            raise KnowledgePackSynthesisResponseError("core synthesis unexpectedly returned incomplete research")
        if result.status is CoreFindingSynthesisStatus.INSUFFICIENT_EVIDENCE:
            raise KnowledgePackSynthesisResponseError("core synthesis returned insufficient evidence")
        return result.findings

    def _non_complete_result(
        self,
        context: PackSynthesisContext,
        status: KnowledgePackSynthesisStatus,
        *,
        incomplete_areas: list[ResearchArea],
        insufficient_evidence_areas: list[ResearchArea],
        issue_kind: KnowledgePackSynthesisIssueKind,
        message: str,
    ) -> KnowledgePackSynthesisResult:
        issue_areas = incomplete_areas or insufficient_evidence_areas or [None]
        return KnowledgePackSynthesisResult(
            plan_id=context.plan_id,
            niche=context.niche,
            geography=context.geography,
            status=status,
            pack=None,
            incomplete_areas=incomplete_areas,
            insufficient_evidence_areas=insufficient_evidence_areas,
            issues=[
                KnowledgePackSynthesisIssue(area=area, kind=issue_kind, message=message)
                for area in issue_areas
            ],
        )


def area_synthesis_input(
    result: QuestionRelevanceResult,
    max_facts: int = DEFAULT_MAX_PACK_FACTS_PER_SECTION,
) -> AreaSynthesisInput:
    _validate_max_facts(max_facts)
    _validate_assessment_fact_identity(result.assessments)
    eligible = tuple(
        assessment
        for assessment in result.assessments
        if assessment.verdict in {RelevanceVerdict.DIRECTLY_RELEVANT, RelevanceVerdict.SUPPORTING_CONTEXT}
    )
    if len(eligible) > max_facts:
        raise KnowledgePackSynthesisInputError("eligible fact count exceeds max_facts")
    direct = tuple(assessment for assessment in eligible if assessment.verdict is RelevanceVerdict.DIRECTLY_RELEVANT)
    supporting = tuple(assessment for assessment in eligible if assessment.verdict is RelevanceVerdict.SUPPORTING_CONTEXT)
    return AreaSynthesisInput(
        area=result.area,
        question_id=result.question_id,
        question=result.question,
        complete=result.complete,
        eligible_assessments=eligible,
        direct_assessments=direct,
        supporting_context_assessments=supporting,
    )


def build_pain_signal_result(
    *,
    pain_points: AreaSynthesisInput,
    buying_signals: AreaSynthesisInput,
    negative_signals: AreaSynthesisInput,
    timing_signals: AreaSynthesisInput,
    raw_payload: object,
) -> PainSignalSynthesisResult:
    if not isinstance(raw_payload, dict):
        raise KnowledgePackSynthesisResponseError("pain/signal response must be an object")
    try:
        raw = _RawPainSignalResponse.model_validate(raw_payload)
    except ValidationError as exc:
        raise KnowledgePackSynthesisResponseError("pain/signal response is invalid") from exc

    pains = [
        _pain_point_from_raw(raw_item, index, pain_points)
        for index, raw_item in enumerate(raw.pain_points, start=1)
    ]
    return PainSignalSynthesisResult(
        pain_points=pains,
        buying_signals=[
            _signal_from_raw(raw_item, index, SignalCategory.BUYING, buying_signals)
            for index, raw_item in enumerate(raw.buying_signals, start=1)
        ],
        negative_signals=[
            _signal_from_raw(raw_item, index, SignalCategory.NEGATIVE, negative_signals)
            for index, raw_item in enumerate(raw.negative_signals, start=1)
        ],
        timing_signals=[
            _signal_from_raw(raw_item, index, SignalCategory.TIMING, timing_signals)
            for index, raw_item in enumerate(raw.timing_signals, start=1)
        ],
    )


def build_service_opportunities(
    *,
    context: PackSynthesisContext,
    service_opportunities: AreaSynthesisInput,
    pain_points: Sequence[PainPoint],
    raw_payload: object,
) -> list[ServiceOpportunity]:
    if not isinstance(raw_payload, dict):
        raise KnowledgePackSynthesisResponseError("service opportunity response must be an object")
    try:
        raw = _RawServiceOpportunityResponse.model_validate(raw_payload)
    except ValidationError as exc:
        raise KnowledgePackSynthesisResponseError("service opportunity response is invalid") from exc

    service_key_map = {f"service_{index}": value for index, value in enumerate(context.available_services, start=1)}
    pain_key_map = {f"pain_{index}": pain.id for index, pain in enumerate(pain_points, start=1)}
    opportunities: list[ServiceOpportunity] = []
    for index, raw_item in enumerate(raw.service_opportunities, start=1):
        service_name = service_key_map.get(raw_item.service_key)
        if service_name is None:
            raise KnowledgePackSynthesisResponseError("service opportunity references unknown service key")
        problem_ids = [_resolve_key(pain_key_map, key, "pain key") for key in raw_item.problem_keys]
        evidence_ids = _evidence_ids_from_keys(raw_item.supporting_fact_keys, service_opportunities)
        _require_direct_evidence(evidence_ids, service_opportunities)
        opportunity = ServiceOpportunity(
            id=service_opportunity_id_for(
                service_name=service_name,
                problem_ids=problem_ids,
                target_profiles=[profile.value for profile in raw_item.target_profiles],
                rationale=raw_item.rationale,
                evidence_ids=evidence_ids,
            ),
            service_name=service_name,
            problem_ids=problem_ids,
            target_profiles=raw_item.target_profiles,
            rationale=raw_item.rationale,
            evidence_ids=evidence_ids,
            confidence=raw_item.confidence,
        )
        opportunities.append(opportunity)
    _ensure_unique_item_ids(opportunities, "service opportunity IDs")
    _validate_service_names_against_available(opportunities, context.available_services)
    return opportunities


def build_prospect_profiles(
    *,
    prospect_profiles: AreaSynthesisInput,
    rejection_criteria: AreaSynthesisInput,
    buying_signals: Sequence[Signal],
    negative_signals: Sequence[Signal],
    timing_signals: Sequence[Signal],
    service_opportunities: Sequence[ServiceOpportunity],
    raw_payload: object,
) -> ProspectProfiles:
    if not isinstance(raw_payload, dict):
        raise KnowledgePackSynthesisResponseError("prospect profiles response must be an object")
    try:
        raw = _RawProspectProfilesResponse.model_validate(raw_payload)
    except ValidationError as exc:
        raise KnowledgePackSynthesisResponseError("prospect profiles response is invalid") from exc

    signal_key_map = {
        **{f"buying_signal_{index}": signal.id for index, signal in enumerate(buying_signals, start=1)},
        **{f"negative_signal_{index}": signal.id for index, signal in enumerate(negative_signals, start=1)},
        **{f"timing_signal_{index}": signal.id for index, signal in enumerate(timing_signals, start=1)},
    }
    opportunity_key_map = {
        f"opportunity_{index}": opportunity.id
        for index, opportunity in enumerate(service_opportunities, start=1)
    }
    evidence_input = _merge_area_inputs(prospect_profiles, rejection_criteria)
    profiles = ProspectProfiles(
        healthy_high_value=_profile_from_raw(
            raw.healthy_high_value,
            evidence_input,
            signal_key_map,
            opportunity_key_map,
            allow_recommendations=True,
        ),
        healthy_mid_value=_profile_from_raw(
            raw.healthy_mid_value,
            evidence_input,
            signal_key_map,
            opportunity_key_map,
            allow_recommendations=True,
        ),
        struggling_viable=_profile_from_raw(
            raw.struggling_viable,
            evidence_input,
            signal_key_map,
            opportunity_key_map,
            allow_recommendations=True,
        ),
        reject=_profile_from_raw(
            raw.reject,
            evidence_input,
            signal_key_map,
            opportunity_key_map,
            allow_recommendations=False,
        ),
    )
    _validate_profile_references_before_pack(
        profiles,
        [*buying_signals, *negative_signals, *timing_signals],
        service_opportunities,
    )
    return profiles


def build_scoring_model(
    *,
    scoring_inputs: AreaSynthesisInput,
    raw_payload: object,
) -> ScoringModel:
    if not isinstance(raw_payload, dict):
        raise KnowledgePackSynthesisResponseError("scoring response must be an object")
    try:
        raw = _RawScoringResponse.model_validate(raw_payload)
    except ValidationError as exc:
        raise KnowledgePackSynthesisResponseError("scoring response is invalid") from exc

    evidence_ids_by_dimension: list[list[str]] = []
    for raw_item in raw.dimensions:
        evidence_ids = _evidence_ids_from_keys(raw_item.supporting_fact_keys, scoring_inputs)
        _require_direct_evidence(evidence_ids, scoring_inputs)
        evidence_ids_by_dimension.append(evidence_ids)

    weights = _normalize_scoring_weights([raw_item.weight for raw_item in raw.dimensions])
    dimensions = [
        _scoring_dimension_from_raw(
            raw_item,
            index,
            evidence_ids=evidence_ids_by_dimension[index - 1],
            weight=weights[index - 1],
        )
        for index, raw_item in enumerate(raw.dimensions, start=1)
    ]
    try:
        return ScoringModel(dimensions=dimensions)
    except ValidationError as exc:
        raise KnowledgePackSynthesisResponseError("scoring dimensions are invalid") from exc


def pack_research_questions_from_plan(plan: NicheResearchPlan) -> list[PackResearchQuestion]:
    return [
        PackResearchQuestion(
            id=question.question_id,
            question=question.question,
            purpose=f"Guide evidence collection for {', '.join(area.value for area in [question.area])}.",
            priority=Priority.HIGH,
        )
        for question in plan.questions
    ]


def pack_confidence(
    *,
    business_model: Sequence,
    industry_economics: Sequence,
    customer_acquisition: Sequence,
    common_pain_points: Sequence,
    buying_signals: Sequence,
    negative_signals: Sequence,
    timing_signals: Sequence,
    prospect_profiles: ProspectProfiles,
    service_opportunities: Sequence,
    scoring_model: ScoringModel,
    section_coverage: float,
) -> float:
    confidences: list[float] = []
    for collection in (
        business_model,
        industry_economics,
        customer_acquisition,
        common_pain_points,
        buying_signals,
        negative_signals,
        timing_signals,
        service_opportunities,
        scoring_model.dimensions,
    ):
        confidences.extend(float(item.confidence) for item in collection)
    confidences.extend(float(profile.confidence) for profile in _profile_list(prospect_profiles))
    if not confidences:
        return 0.0
    return round((sum(confidences) / len(confidences)) * section_coverage, 6)


def assemble_source_evidence(
    item_collections: Iterable[Iterable[object]],
    inputs_by_area: Mapping[ResearchArea, AreaSynthesisInput],
) -> list[FactEvidenceRecord]:
    facts_by_id: dict[str, FactEvidenceRecord] = {}
    for area_input in inputs_by_area.values():
        for assessment in area_input.eligible_assessments:
            existing = facts_by_id.get(assessment.fact.id)
            if existing is not None and _fact_payload(existing) != _fact_payload(assessment.fact):
                raise KnowledgePackSynthesisIntegrityError("duplicate fact IDs must have identical payloads")
            facts_by_id[assessment.fact.id] = assessment.fact

    cited_ids: list[str] = []
    for collection in item_collections:
        for item in collection:
            for evidence_id in getattr(item, "evidence_ids", []):
                if evidence_id not in cited_ids:
                    cited_ids.append(evidence_id)

    source_evidence: list[FactEvidenceRecord] = []
    for evidence_id in cited_ids:
        fact = facts_by_id.get(evidence_id)
        if fact is None:
            raise KnowledgePackSynthesisIntegrityError("pack item references unknown source evidence")
        source_evidence.append(fact)
    return source_evidence


def pain_point_id_for(*, name: str, description: str, evidence_ids: Sequence[str]) -> str:
    return _hashed_id(PAIN_POINT_ID_PREFIX, [PAIN_POINT_ID_VERSION, _norm(name), _norm(description), list(evidence_ids)])


def signal_id_for(*, category: SignalCategory, name: str, description: str, evidence_ids: Sequence[str]) -> str:
    return _hashed_id(
        SIGNAL_ID_PREFIX,
        [SIGNAL_ID_VERSION, category.value, _norm(name), _norm(description), list(evidence_ids)],
    )


def service_opportunity_id_for(
    *,
    service_name: str,
    problem_ids: Sequence[str],
    target_profiles: Sequence[str],
    rationale: str,
    evidence_ids: Sequence[str],
) -> str:
    return _hashed_id(
        SERVICE_OPPORTUNITY_ID_PREFIX,
        [
            SERVICE_OPPORTUNITY_ID_VERSION,
            normalize_service_name(service_name),
            list(problem_ids),
            list(target_profiles),
            _norm(rationale),
            list(evidence_ids),
        ],
    )


def scoring_dimension_id_for(*, name: str, description: str, evidence_ids: Sequence[str]) -> str:
    return _hashed_id(SCORING_DIMENSION_ID_PREFIX, [SCORING_DIMENSION_ID_VERSION, _norm(name), _norm(description), list(evidence_ids)])


def raw_pain_signal_response_json_schema() -> dict:
    schema = _RawPainSignalResponse.model_json_schema()
    schema["title"] = "RawPainSignalSynthesisResponse"
    return schema


def raw_service_opportunity_response_json_schema() -> dict:
    schema = _RawServiceOpportunityResponse.model_json_schema()
    schema["title"] = "RawServiceOpportunitySynthesisResponse"
    return schema


def raw_prospect_profiles_response_json_schema() -> dict:
    schema = _RawProspectProfilesResponse.model_json_schema()
    schema["title"] = "RawProspectProfilesSynthesisResponse"
    return schema


def raw_scoring_response_json_schema() -> dict:
    schema = _RawScoringResponse.model_json_schema()
    schema["title"] = "RawScoringModelSynthesisResponse"
    return schema


def model_fact_items(area_input: AreaSynthesisInput) -> list[dict[str, object]]:
    return [
        {
            "fact_key": f"fact_{index}",
            "claim": assessment.fact.claim,
            "evidence_text": assessment.fact.source.evidence_text,
            "source_url": str(assessment.fact.source.url),
            "relevance_verdict": assessment.verdict.value,
            "relevance_confidence": assessment.confidence,
            "relevance_rationale": assessment.rationale,
        }
        for index, assessment in enumerate(area_input.eligible_assessments, start=1)
    ]


def model_available_services(context: PackSynthesisContext) -> list[dict[str, str]]:
    return [
        {"service_key": f"service_{index}", "service_name": service}
        for index, service in enumerate(context.available_services, start=1)
    ]


def model_pain_items(pain_points: Sequence[PainPoint]) -> list[dict[str, str]]:
    return [
        {"pain_key": f"pain_{index}", "name": pain.name, "description": pain.description}
        for index, pain in enumerate(pain_points, start=1)
    ]


def model_signal_items(
    *,
    buying_signals: Sequence[Signal],
    negative_signals: Sequence[Signal],
    timing_signals: Sequence[Signal],
) -> list[dict[str, str]]:
    return [
        *[
            {"signal_key": f"buying_signal_{index}", "category": "BUYING", "name": signal.name, "description": signal.description}
            for index, signal in enumerate(buying_signals, start=1)
        ],
        *[
            {"signal_key": f"negative_signal_{index}", "category": "NEGATIVE", "name": signal.name, "description": signal.description}
            for index, signal in enumerate(negative_signals, start=1)
        ],
        *[
            {"signal_key": f"timing_signal_{index}", "category": "TIMING", "name": signal.name, "description": signal.description}
            for index, signal in enumerate(timing_signals, start=1)
        ],
    ]


def model_opportunity_items(opportunities: Sequence[ServiceOpportunity]) -> list[dict[str, str]]:
    return [
        {"opportunity_key": f"opportunity_{index}", "service_name": opportunity.service_name, "rationale": opportunity.rationale}
        for index, opportunity in enumerate(opportunities, start=1)
    ]


def _validate_plan_relevance_identity(
    plan: NicheResearchPlan,
    relevance: ResearchPlanRelevanceResult,
) -> None:
    if relevance.plan_id != plan.plan_id:
        raise KnowledgePackSynthesisIntegrityError("relevance.plan_id does not match plan.plan_id")
    if relevance.niche != plan.niche:
        raise KnowledgePackSynthesisIntegrityError("relevance.niche does not match plan.niche")
    if relevance.geography != plan.geography:
        raise KnowledgePackSynthesisIntegrityError("relevance.geography does not match plan.geography")


def _question_results_by_area(
    plan: NicheResearchPlan,
    relevance: ResearchPlanRelevanceResult,
) -> dict[ResearchArea, QuestionRelevanceResult]:
    plan_questions_by_id = {question.question_id: question for question in plan.questions}
    results_by_area: dict[ResearchArea, QuestionRelevanceResult] = {}
    for result in relevance.question_results:
        question = plan_questions_by_id.get(result.question_id)
        if question is None:
            raise KnowledgePackSynthesisIntegrityError("question relevance result references unknown question_id")
        if result.area is not question.area:
            raise KnowledgePackSynthesisIntegrityError("question relevance result area does not match plan question")
        if result.question != question.question:
            raise KnowledgePackSynthesisIntegrityError("question relevance result text does not match plan question")
        if result.area in results_by_area:
            raise KnowledgePackSynthesisIntegrityError("duplicate question relevance area")
        results_by_area[result.area] = result

    missing = [area for area in ResearchArea if area not in results_by_area]
    for question in plan.questions:
        if question.area in missing:
            results_by_area[question.area] = QuestionRelevanceResult(
                area=question.area,
                question_id=question.question_id,
                question=question.question,
                complete=False,
                assessments=[],
            )
    return results_by_area


def _pain_point_from_raw(raw: _RawPainPoint, index: int, area_input: AreaSynthesisInput) -> PainPoint:
    evidence_ids = _evidence_ids_from_keys(raw.supporting_fact_keys, area_input)
    _require_direct_evidence(evidence_ids, area_input)
    return PainPoint(
        id=pain_point_id_for(name=raw.name, description=raw.description, evidence_ids=evidence_ids),
        name=raw.name,
        description=raw.description,
        commercial_relevance=raw.commercial_relevance,
        evidence_ids=evidence_ids,
        confidence=raw.confidence,
    )


def _signal_from_raw(raw: _RawSignal, index: int, category: SignalCategory, area_input: AreaSynthesisInput) -> Signal:
    del index
    evidence_ids = _evidence_ids_from_keys(raw.supporting_fact_keys, area_input)
    _require_direct_evidence(evidence_ids, area_input)
    return Signal(
        id=signal_id_for(category=category, name=raw.name, description=raw.description, evidence_ids=evidence_ids),
        name=raw.name,
        description=raw.description,
        evidence_ids=evidence_ids,
        confidence=raw.confidence,
    )


def _profile_from_raw(
    raw: _RawProspectProfile,
    area_input: AreaSynthesisInput,
    signal_key_map: Mapping[str, str],
    opportunity_key_map: Mapping[str, str],
    *,
    allow_recommendations: bool,
) -> ProspectProfile:
    if raw.recommended_service_opportunity_keys and not allow_recommendations:
        raise KnowledgePackSynthesisResponseError("reject profile must not recommend service opportunities")
    evidence_ids = _evidence_ids_from_keys(raw.supporting_fact_keys, area_input)
    _require_direct_evidence(evidence_ids, area_input)
    return ProspectProfile(
        description=raw.description,
        qualifying_signal_ids=[
            _resolve_key(signal_key_map, key, "signal key")
            for key in raw.qualifying_signal_keys
        ],
        disqualifying_signal_ids=[
            _resolve_key(signal_key_map, key, "signal key")
            for key in raw.disqualifying_signal_keys
        ],
        recommended_service_opportunity_ids=[
            _resolve_key(opportunity_key_map, key, "opportunity key")
            for key in raw.recommended_service_opportunity_keys
        ],
        evidence_ids=evidence_ids,
        confidence=raw.confidence,
    )


def _scoring_dimension_from_raw(
    raw: _RawScoringDimension,
    index: int,
    *,
    evidence_ids: Sequence[str],
    weight: float,
) -> ScoringDimension:
    del index
    return ScoringDimension(
        id=scoring_dimension_id_for(name=raw.name, description=raw.description, evidence_ids=evidence_ids),
        name=raw.name,
        description=raw.description,
        weight=weight,
        evidence_ids=evidence_ids,
        confidence=raw.confidence,
    )


def _evidence_ids_from_keys(keys: Sequence[str], area_input: AreaSynthesisInput) -> list[str]:
    key_map = {
        f"fact_{index}": assessment.fact.id
        for index, assessment in enumerate(area_input.eligible_assessments, start=1)
    }
    return [_resolve_key(key_map, key, "fact key") for key in keys]


def _require_direct_evidence(evidence_ids: Sequence[str], area_input: AreaSynthesisInput) -> None:
    direct_ids = set(area_input.direct_fact_ids)
    if not any(evidence_id in direct_ids for evidence_id in evidence_ids):
        raise KnowledgePackSynthesisResponseError("pack item lacks directly relevant evidence")


def _normalize_scoring_weights(weights: Sequence[float]) -> list[float]:
    if not weights:
        raise KnowledgePackSynthesisResponseError("scoring weights are required")

    decimal_weights: list[Decimal] = []
    for weight in weights:
        try:
            decimal_weight = Decimal(str(weight))
        except (InvalidOperation, ValueError) as exc:
            raise KnowledgePackSynthesisResponseError("scoring weight must be finite") from exc
        if not decimal_weight.is_finite():
            raise KnowledgePackSynthesisResponseError("scoring weight must be finite")
        if decimal_weight <= 0:
            raise KnowledgePackSynthesisResponseError("scoring weight must be positive")
        decimal_weights.append(decimal_weight)

    raw_total = sum(decimal_weights, Decimal("0"))
    if not raw_total.is_finite() or raw_total <= 0:
        raise KnowledgePackSynthesisResponseError("scoring weight total must be positive")

    normalized: list[Decimal] = []
    running_total = Decimal("0")
    for decimal_weight in decimal_weights[:-1]:
        final_weight = ((decimal_weight / raw_total) * SCORING_WEIGHT_TOTAL).quantize(
            SCORING_WEIGHT_QUANTUM,
            rounding=ROUND_HALF_UP,
        )
        if final_weight <= 0 or final_weight > SCORING_WEIGHT_TOTAL:
            raise KnowledgePackSynthesisResponseError("normalized scoring weight is invalid")
        normalized.append(final_weight)
        running_total += final_weight

    final_weight = SCORING_WEIGHT_TOTAL - running_total
    if final_weight <= 0 or final_weight > SCORING_WEIGHT_TOTAL:
        raise KnowledgePackSynthesisResponseError("normalized scoring weight is invalid")
    normalized.append(final_weight)
    return [float(weight) for weight in normalized]


def _merge_area_inputs(first: AreaSynthesisInput, second: AreaSynthesisInput) -> AreaSynthesisInput:
    assessments: list[QuestionFactRelevance] = []
    for assessment in [*first.eligible_assessments, *second.eligible_assessments]:
        if all(existing.fact.id != assessment.fact.id for existing in assessments):
            assessments.append(assessment)
            continue
        existing = next(existing for existing in assessments if existing.fact.id == assessment.fact.id)
        if _fact_payload(existing.fact) != _fact_payload(assessment.fact):
            raise KnowledgePackSynthesisIntegrityError("duplicate fact IDs must have identical payloads")
    direct = tuple(assessment for assessment in assessments if assessment.verdict is RelevanceVerdict.DIRECTLY_RELEVANT)
    supporting = tuple(assessment for assessment in assessments if assessment.verdict is RelevanceVerdict.SUPPORTING_CONTEXT)
    return AreaSynthesisInput(
        area=ResearchArea.PROSPECT_PROFILES,
        question_id=first.question_id,
        question=f"{first.question} {second.question}",
        complete=first.complete and second.complete,
        eligible_assessments=tuple(assessments),
        direct_assessments=direct,
        supporting_context_assessments=supporting,
    )


def _resolve_key(mapping: Mapping[str, str], key: str, label: str) -> str:
    value = mapping.get(key)
    if value is None:
        raise KnowledgePackSynthesisResponseError(f"response references unknown {label}")
    return value


def _validate_service_names_against_available(
    opportunities: Sequence[ServiceOpportunity],
    available_services: Sequence[str],
) -> None:
    available = set(normalize_service_names(list(available_services)))
    for opportunity in opportunities:
        if normalize_service_name(opportunity.service_name) not in available:
            raise KnowledgePackSynthesisIntegrityError("service opportunity references unavailable service")


def _validate_service_problem_references_before_pack(
    opportunities: Sequence[ServiceOpportunity],
    pain_points: Sequence[PainPoint],
) -> None:
    pain_ids = {pain.id for pain in pain_points}
    for opportunity in opportunities:
        unknown = set(opportunity.problem_ids) - pain_ids
        if unknown:
            raise KnowledgePackSynthesisIntegrityError("service opportunity references unknown pain point")


def _validate_profile_references_before_pack(
    profiles: ProspectProfiles,
    signals: Sequence[Signal],
    opportunities: Sequence[ServiceOpportunity],
) -> None:
    signal_ids = {signal.id for signal in signals}
    opportunity_ids = {opportunity.id for opportunity in opportunities}
    for profile in _profile_list(profiles):
        if set(profile.qualifying_signal_ids) - signal_ids:
            raise KnowledgePackSynthesisIntegrityError("profile references unknown qualifying signal")
        if set(profile.disqualifying_signal_ids) - signal_ids:
            raise KnowledgePackSynthesisIntegrityError("profile references unknown disqualifying signal")
        if set(profile.recommended_service_opportunity_ids) - opportunity_ids:
            raise KnowledgePackSynthesisIntegrityError("profile references unknown service opportunity")


def _validate_fact_only_source_evidence(records: Sequence[object]) -> None:
    for record in records:
        if not isinstance(record, FactEvidenceRecord):
            raise KnowledgePackSynthesisIntegrityError("Task 16B source_evidence must contain FACT records only")


def _validate_assessment_fact_identity(assessments: Sequence[QuestionFactRelevance]) -> None:
    facts_by_id: dict[str, dict] = {}
    for assessment in assessments:
        payload = assessment.fact.model_dump(mode="json")
        existing = facts_by_id.get(assessment.fact.id)
        if existing is not None:
            if existing != payload:
                raise KnowledgePackSynthesisIntegrityError("duplicate fact IDs must have identical payloads")
            raise KnowledgePackSynthesisIntegrityError("duplicate fact IDs are not allowed")
        facts_by_id[assessment.fact.id] = payload


def _validate_max_facts(value: int) -> None:
    if value < 1 or value > MAX_PACK_FACTS_PER_SECTION_UPPER_BOUND:
        raise KnowledgePackSynthesisInputError("max_facts is outside supported bounds")


def _ensure_unique_values(values: Sequence[str], label: str) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"{label} values must be unique")


def _ensure_unique_item_ids(items: Iterable[object], label: str) -> None:
    values = [getattr(item, "id") for item in items]
    if len(set(values)) != len(values):
        raise KnowledgePackSynthesisResponseError(f"duplicate {label}")


def _profile_list(profiles: ProspectProfiles) -> list[ProspectProfile]:
    return [
        profiles.healthy_high_value,
        profiles.healthy_mid_value,
        profiles.struggling_viable,
        profiles.reject,
    ]


def _fact_payload(fact: FactEvidenceRecord) -> dict:
    return fact.model_dump(mode="json")


def _nonblank_text(value: str) -> str:
    if not value or not value.strip():
        raise ValueError("field must not be blank")
    return value


def _norm(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def _hashed_id(prefix: str, material: list[object]) -> str:
    encoded = json.dumps(material, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return f"{prefix}_{hashlib.sha256(encoded).hexdigest()[:PACK_ID_DIGEST_CHARS]}"
