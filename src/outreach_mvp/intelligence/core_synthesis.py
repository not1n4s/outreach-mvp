"""Evidence-backed synthesis for core Niche Knowledge Pack findings."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
import re
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from outreach_mvp.intelligence.relevance import RelevanceVerdict
from outreach_mvp.intelligence.research_plan import ResearchArea
from outreach_mvp.intelligence.research_plan_relevance import QuestionFactRelevance
from outreach_mvp.models.niche_pack import SupportedFinding


DEFAULT_MAX_CORE_SYNTHESIS_FACTS = 8
MAX_CORE_SYNTHESIS_FACTS_UPPER_BOUND = 20
DEFAULT_MAX_CORE_FINDINGS = 4
MAX_CORE_FINDINGS_UPPER_BOUND = 8
DEFAULT_MAX_CORE_FINDING_STATEMENT_CHARS = 500
CORE_FINDING_ID_VERSION = "core-supported-finding-v1"
CORE_FINDING_ID_PREFIX = "finding"
CORE_FINDING_ID_DIGEST_CHARS = 24
CORE_SYNTHESIS_FACT_KEY_PREFIX = "fact"


class CoreFindingSection(StrEnum):
    BUSINESS_MODEL = "BUSINESS_MODEL"
    INDUSTRY_ECONOMICS = "INDUSTRY_ECONOMICS"
    CUSTOMER_ACQUISITION = "CUSTOMER_ACQUISITION"


CORE_FINDING_SECTION_TO_RESEARCH_AREA: dict[CoreFindingSection, ResearchArea] = {
    CoreFindingSection.BUSINESS_MODEL: ResearchArea.INDUSTRY_BUSINESS_MODEL,
    CoreFindingSection.INDUSTRY_ECONOMICS: ResearchArea.ECONOMICS,
    CoreFindingSection.CUSTOMER_ACQUISITION: ResearchArea.CUSTOMER_ACQUISITION,
}


class CoreFindingSynthesisStatus(StrEnum):
    SYNTHESIZED = "SYNTHESIZED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    INCOMPLETE_RESEARCH = "INCOMPLETE_RESEARCH"


class CoreFindingSynthesisIssueKind(StrEnum):
    INCOMPLETE_RESEARCH = "INCOMPLETE_RESEARCH"
    INSUFFICIENT_DIRECT_EVIDENCE = "INSUFFICIENT_DIRECT_EVIDENCE"
    NO_SUPPORTED_FINDINGS = "NO_SUPPORTED_FINDINGS"


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CoreFindingSynthesisLimits(_StrictModel):
    """Bound inputs and outputs for one core finding synthesis call."""

    max_facts: int = Field(
        default=DEFAULT_MAX_CORE_SYNTHESIS_FACTS,
        ge=1,
        le=MAX_CORE_SYNTHESIS_FACTS_UPPER_BOUND,
    )
    max_findings: int = Field(
        default=DEFAULT_MAX_CORE_FINDINGS,
        ge=1,
        le=MAX_CORE_FINDINGS_UPPER_BOUND,
    )


class CoreFindingSynthesisContext(_StrictModel):
    """Provider-neutral context for one core Knowledge Pack section."""

    niche: str
    geography: str
    section: CoreFindingSection
    area: ResearchArea
    question_id: str
    question: str
    research_complete: bool

    @field_validator("niche", "geography", "question_id", "question")
    @classmethod
    def required_strings_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("field must not be blank")
        return _normalize_inline_whitespace(value)

    @model_validator(mode="after")
    def area_must_match_section(self) -> CoreFindingSynthesisContext:
        if self.area is not research_area_for_core_section(self.section):
            raise ValueError("area must correspond to section")
        return self


class CoreSupportedFinding(_StrictModel):
    """Provider-neutral finding proposal with Python-owned identity."""

    finding_id: str = Field(max_length=96)
    statement: str = Field(max_length=DEFAULT_MAX_CORE_FINDING_STATEMENT_CHARS)
    evidence_ids: list[str] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("finding_id", "statement")
    @classmethod
    def required_strings_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("field must not be blank")
        return value

    @field_validator("evidence_ids")
    @classmethod
    def evidence_ids_must_be_nonblank_and_unique(cls, value: list[str]) -> list[str]:
        _ensure_nonblank_unique(value, "evidence_ids")
        return value

    def to_supported_finding(self) -> SupportedFinding:
        return SupportedFinding(
            id=self.finding_id,
            statement=self.statement,
            evidence_ids=self.evidence_ids,
            confidence=self.confidence,
        )


class CoreFindingSynthesisIssue(_StrictModel):
    """Sanitized issue metadata for deterministic no-model synthesis outcomes."""

    kind: CoreFindingSynthesisIssueKind
    message: str

    @field_validator("message")
    @classmethod
    def message_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("message must not be blank")
        return value


class CoreFindingSynthesisResult(_StrictModel):
    """Result for one core section/question synthesis attempt."""

    section: CoreFindingSection
    area: ResearchArea
    question_id: str
    research_complete: bool
    status: CoreFindingSynthesisStatus
    findings: list[SupportedFinding] = Field(default_factory=list)
    eligible_direct_fact_ids: list[str] = Field(default_factory=list)
    supporting_context_fact_ids: list[str] = Field(default_factory=list)
    issues: list[CoreFindingSynthesisIssue] = Field(default_factory=list)

    @field_validator("question_id")
    @classmethod
    def question_id_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("question_id must not be blank")
        return value

    @field_validator("eligible_direct_fact_ids", "supporting_context_fact_ids")
    @classmethod
    def fact_id_lists_must_be_nonblank_and_unique(cls, value: list[str]) -> list[str]:
        _ensure_nonblank_unique(value, "fact ID list")
        return value

    @model_validator(mode="after")
    def result_must_be_consistent(self) -> CoreFindingSynthesisResult:
        if self.area is not research_area_for_core_section(self.section):
            raise ValueError("area must correspond to section")
        if self.status is CoreFindingSynthesisStatus.SYNTHESIZED and not self.findings:
            raise ValueError("synthesized result requires findings")
        if self.status is not CoreFindingSynthesisStatus.SYNTHESIZED and self.findings:
            raise ValueError("non-synthesized result must not include findings")
        return self


class CoreFindingSynthesizer(Protocol):
    def synthesize(
        self,
        context: CoreFindingSynthesisContext,
        assessments: Sequence[QuestionFactRelevance],
    ) -> CoreFindingSynthesisResult:
        ...


class CoreSynthesisError(Exception):
    """Base error for core finding synthesis."""


class CoreSynthesisInputError(CoreSynthesisError, ValueError):
    """Raised for invalid caller input or synthesizer configuration."""


class CoreSynthesisResponseError(CoreSynthesisError):
    """Raised for provider/transport failures or malformed semantic output."""


class _RawCoreFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    statement: str = Field(max_length=DEFAULT_MAX_CORE_FINDING_STATEMENT_CHARS)
    supporting_fact_keys: list[str] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("statement")
    @classmethod
    def statement_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("statement must not be blank")
        return value

    @field_validator("supporting_fact_keys")
    @classmethod
    def supporting_fact_keys_must_be_nonblank_and_unique(cls, value: list[str]) -> list[str]:
        _ensure_nonblank_unique(value, "supporting_fact_keys")
        return value


class _RawCoreFindingResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    findings: list[_RawCoreFinding] = Field(max_length=DEFAULT_MAX_CORE_FINDINGS)


@dataclass(frozen=True)
class PreparedCoreSynthesisInput:
    context: CoreFindingSynthesisContext
    eligible_assessments: list[QuestionFactRelevance]
    direct_assessments: list[QuestionFactRelevance]
    supporting_context_assessments: list[QuestionFactRelevance]

    @property
    def eligible_direct_fact_ids(self) -> list[str]:
        return [assessment.fact.id for assessment in self.direct_assessments]

    @property
    def supporting_context_fact_ids(self) -> list[str]:
        return [assessment.fact.id for assessment in self.supporting_context_assessments]

    @property
    def needs_model(self) -> bool:
        return self.context.research_complete and bool(self.direct_assessments)


def research_area_for_core_section(section: CoreFindingSection) -> ResearchArea:
    return CORE_FINDING_SECTION_TO_RESEARCH_AREA[CoreFindingSection(section)]


def core_section_for_research_area(area: ResearchArea) -> CoreFindingSection:
    for section, mapped_area in CORE_FINDING_SECTION_TO_RESEARCH_AREA.items():
        if mapped_area is area:
            return section
    raise CoreSynthesisInputError("ResearchArea is not supported for core finding synthesis")


def core_synthesis_fact_key_for_index(index: int) -> str:
    if index < 1:
        raise ValueError("index must be positive")
    return f"{CORE_SYNTHESIS_FACT_KEY_PREFIX}_{index}"


def raw_core_finding_response_json_schema(
    *,
    max_findings: int = DEFAULT_MAX_CORE_FINDINGS,
    max_statement_chars: int = DEFAULT_MAX_CORE_FINDING_STATEMENT_CHARS,
) -> dict[str, Any]:
    """Return the raw core synthesis response JSON Schema derived from Pydantic."""

    schema = _RawCoreFindingResponse.model_json_schema()
    schema["title"] = "RawCoreFindingSynthesisResponse"
    schema["properties"]["findings"]["maxItems"] = max_findings
    raw_finding_definition = schema.get("$defs", {}).get("_RawCoreFinding")
    if isinstance(raw_finding_definition, dict):
        properties = raw_finding_definition.get("properties", {})
        if isinstance(properties, dict) and isinstance(properties.get("statement"), dict):
            properties["statement"]["maxLength"] = max_statement_chars
    return schema


def prepare_core_finding_synthesis_input(
    context: CoreFindingSynthesisContext,
    assessments: Sequence[QuestionFactRelevance],
    *,
    max_facts: int = DEFAULT_MAX_CORE_SYNTHESIS_FACTS,
) -> PreparedCoreSynthesisInput:
    """Validate and partition question-relative FACT assessments for synthesis."""

    context = CoreFindingSynthesisContext.model_validate(context)
    _validate_max_facts(max_facts)

    assessment_list = list(assessments)
    _validate_assessment_identity(assessment_list)

    eligible = [
        assessment
        for assessment in assessment_list
        if assessment.verdict
        in {
            RelevanceVerdict.DIRECTLY_RELEVANT,
            RelevanceVerdict.SUPPORTING_CONTEXT,
        }
    ]
    if len(eligible) > max_facts:
        raise CoreSynthesisInputError("eligible fact count exceeds max_facts")

    direct = [
        assessment
        for assessment in eligible
        if assessment.verdict is RelevanceVerdict.DIRECTLY_RELEVANT
    ]
    supporting = [
        assessment
        for assessment in eligible
        if assessment.verdict is RelevanceVerdict.SUPPORTING_CONTEXT
    ]
    return PreparedCoreSynthesisInput(
        context=context,
        eligible_assessments=eligible,
        direct_assessments=direct,
        supporting_context_assessments=supporting,
    )


def deterministic_core_finding_result_for_prepared_input(
    prepared: PreparedCoreSynthesisInput,
) -> CoreFindingSynthesisResult | None:
    """Return a no-model result when synthesis would be indefensible."""

    if not prepared.context.research_complete:
        return CoreFindingSynthesisResult(
            section=prepared.context.section,
            area=prepared.context.area,
            question_id=prepared.context.question_id,
            research_complete=prepared.context.research_complete,
            status=CoreFindingSynthesisStatus.INCOMPLETE_RESEARCH,
            findings=[],
            eligible_direct_fact_ids=prepared.eligible_direct_fact_ids,
            supporting_context_fact_ids=prepared.supporting_context_fact_ids,
            issues=[
                CoreFindingSynthesisIssue(
                    kind=CoreFindingSynthesisIssueKind.INCOMPLETE_RESEARCH,
                    message="Research is incomplete; synthesis was skipped.",
                )
            ],
        )

    if not prepared.direct_assessments:
        return CoreFindingSynthesisResult(
            section=prepared.context.section,
            area=prepared.context.area,
            question_id=prepared.context.question_id,
            research_complete=prepared.context.research_complete,
            status=CoreFindingSynthesisStatus.INSUFFICIENT_EVIDENCE,
            findings=[],
            eligible_direct_fact_ids=[],
            supporting_context_fact_ids=prepared.supporting_context_fact_ids,
            issues=[
                CoreFindingSynthesisIssue(
                    kind=CoreFindingSynthesisIssueKind.INSUFFICIENT_DIRECT_EVIDENCE,
                    message="No directly relevant evidence is available for synthesis.",
                )
            ],
        )

    return None


def model_core_synthesis_items(
    assessments: Sequence[QuestionFactRelevance],
) -> list[dict[str, object]]:
    """Build model-visible synthesis items without canonical evidence IDs."""

    return [
        {
            "fact_key": core_synthesis_fact_key_for_index(index),
            "claim": assessment.fact.claim,
            "evidence_text": assessment.fact.source.evidence_text,
            "source_url": str(assessment.fact.source.url),
            "relevance_verdict": assessment.verdict.value,
            "relevance_confidence": assessment.confidence,
            "relevance_rationale": assessment.rationale,
        }
        for index, assessment in enumerate(assessments, start=1)
    ]


def build_core_finding_synthesis_result(
    context: CoreFindingSynthesisContext,
    assessments: Sequence[QuestionFactRelevance],
    raw_payload: object,
    *,
    max_facts: int = DEFAULT_MAX_CORE_SYNTHESIS_FACTS,
    max_findings: int = DEFAULT_MAX_CORE_FINDINGS,
    max_statement_chars: int = DEFAULT_MAX_CORE_FINDING_STATEMENT_CHARS,
) -> CoreFindingSynthesisResult:
    """Validate a raw model response and convert it to SupportedFinding values."""

    prepared = prepare_core_finding_synthesis_input(
        context,
        assessments,
        max_facts=max_facts,
    )
    no_model_result = deterministic_core_finding_result_for_prepared_input(prepared)
    if no_model_result is not None:
        return no_model_result

    _validate_max_findings(max_findings)
    if max_statement_chars < 1:
        raise CoreSynthesisInputError("max_statement_chars must be at least 1")
    if not isinstance(raw_payload, dict):
        raise CoreSynthesisResponseError("raw core synthesis response must be an object")
    if "findings" not in raw_payload:
        raise CoreSynthesisResponseError("raw core synthesis response is missing findings")
    raw_findings = raw_payload["findings"]
    if not isinstance(raw_findings, list):
        raise CoreSynthesisResponseError("raw core synthesis findings must be a list")
    if len(raw_findings) > max_findings:
        raise CoreSynthesisResponseError("raw core synthesis findings exceed max_findings")

    key_to_assessment = {
        core_synthesis_fact_key_for_index(index): assessment
        for index, assessment in enumerate(prepared.eligible_assessments, start=1)
    }
    direct_fact_ids = {assessment.fact.id for assessment in prepared.direct_assessments}
    findings: list[SupportedFinding] = []
    seen_statements: set[str] = set()

    for raw_item in raw_findings:
        raw_finding = _validate_raw_core_finding(
            raw_item,
            max_statement_chars=max_statement_chars,
        )
        normalized_statement = _normalize_statement_identity(raw_finding.statement)
        if normalized_statement in seen_statements:
            raise CoreSynthesisResponseError("raw core synthesis response contains duplicate findings")
        seen_statements.add(normalized_statement)

        evidence_ids: list[str] = []
        for fact_key in raw_finding.supporting_fact_keys:
            assessment = key_to_assessment.get(fact_key)
            if assessment is None:
                raise CoreSynthesisResponseError("raw core synthesis finding references unknown fact key")
            evidence_ids.append(assessment.fact.id)

        if not any(evidence_id in direct_fact_ids for evidence_id in evidence_ids):
            raise CoreSynthesisResponseError("core synthesis finding lacks directly relevant evidence")

        proposed = CoreSupportedFinding(
            finding_id=core_supported_finding_id_for(
                section=prepared.context.section,
                statement=raw_finding.statement,
                evidence_ids=evidence_ids,
            ),
            statement=raw_finding.statement,
            evidence_ids=evidence_ids,
            confidence=raw_finding.confidence,
        )
        findings.append(proposed.to_supported_finding())

    if not findings:
        return CoreFindingSynthesisResult(
            section=prepared.context.section,
            area=prepared.context.area,
            question_id=prepared.context.question_id,
            research_complete=prepared.context.research_complete,
            status=CoreFindingSynthesisStatus.INSUFFICIENT_EVIDENCE,
            findings=[],
            eligible_direct_fact_ids=prepared.eligible_direct_fact_ids,
            supporting_context_fact_ids=prepared.supporting_context_fact_ids,
            issues=[
                CoreFindingSynthesisIssue(
                    kind=CoreFindingSynthesisIssueKind.NO_SUPPORTED_FINDINGS,
                    message="No supported findings were synthesized.",
                )
            ],
        )

    return CoreFindingSynthesisResult(
        section=prepared.context.section,
        area=prepared.context.area,
        question_id=prepared.context.question_id,
        research_complete=prepared.context.research_complete,
        status=CoreFindingSynthesisStatus.SYNTHESIZED,
        findings=findings,
        eligible_direct_fact_ids=prepared.eligible_direct_fact_ids,
        supporting_context_fact_ids=prepared.supporting_context_fact_ids,
        issues=[],
    )


def core_supported_finding_id_for(
    *,
    section: CoreFindingSection,
    statement: str,
    evidence_ids: Sequence[str],
) -> str:
    """Generate a deterministic finding ID from stable section/evidence material."""

    material = [
        CORE_FINDING_ID_VERSION,
        CoreFindingSection(section).value,
        _normalize_statement_identity(statement),
        list(evidence_ids),
    ]
    encoded = json.dumps(
        material,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"{CORE_FINDING_ID_PREFIX}_{hashlib.sha256(encoded).hexdigest()[:CORE_FINDING_ID_DIGEST_CHARS]}"


def _validate_assessment_identity(assessments: Sequence[QuestionFactRelevance]) -> None:
    facts_by_id: dict[str, dict[str, object]] = {}
    for assessment in assessments:
        fact_id = assessment.fact.id
        payload = assessment.fact.model_dump(mode="json")
        existing = facts_by_id.get(fact_id)
        if existing is not None:
            if existing != payload:
                raise CoreSynthesisInputError("duplicate fact IDs must have identical payloads")
            raise CoreSynthesisInputError("duplicate fact IDs are not allowed")
        facts_by_id[fact_id] = payload


def _validate_raw_core_finding(
    raw_item: object,
    *,
    max_statement_chars: int,
) -> _RawCoreFinding:
    if not isinstance(raw_item, dict):
        raise CoreSynthesisResponseError("raw core synthesis finding must be an object")
    try:
        raw_finding = _RawCoreFinding.model_validate(raw_item)
    except ValidationError as exc:
        raise CoreSynthesisResponseError("raw core synthesis finding is invalid") from exc
    if len(raw_finding.statement) > max_statement_chars:
        raise CoreSynthesisResponseError("raw core synthesis statement exceeds max_statement_chars")
    return raw_finding


def _validate_max_facts(value: int) -> None:
    if value < 1:
        raise CoreSynthesisInputError("max_facts must be at least 1")
    if value > MAX_CORE_SYNTHESIS_FACTS_UPPER_BOUND:
        raise CoreSynthesisInputError("max_facts exceeds hard upper bound")


def _validate_max_findings(value: int) -> None:
    if value < 1:
        raise CoreSynthesisInputError("max_findings must be at least 1")
    if value > MAX_CORE_FINDINGS_UPPER_BOUND:
        raise CoreSynthesisInputError("max_findings exceeds hard upper bound")


def _ensure_nonblank_unique(values: Iterable[str], label: str) -> None:
    values_list = list(values)
    if any(not value or not value.strip() for value in values_list):
        raise ValueError(f"{label} values must not be blank")
    if len(set(values_list)) != len(values_list):
        raise ValueError(f"{label} values must be unique")


def _normalize_inline_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _normalize_statement_identity(value: str) -> str:
    return _normalize_inline_whitespace(value).casefold()
