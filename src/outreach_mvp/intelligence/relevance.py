"""Question-relative relevance classification for canonical FACT evidence."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
import re
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from outreach_mvp.intelligence.research_plan import ResearchArea
from outreach_mvp.models.evidence import FactEvidenceRecord


DEFAULT_MAX_RELEVANCE_FACTS = 8
MAX_RELEVANCE_FACTS_UPPER_BOUND = 20
DEFAULT_MAX_RELEVANCE_RATIONALE_CHARS = 500
RELEVANCE_ITEM_KEY_PREFIX = "item"


class RelevanceVerdict(StrEnum):
    """Question-relative usefulness of an already canonical FACT."""

    DIRECTLY_RELEVANT = "DIRECTLY_RELEVANT"
    SUPPORTING_CONTEXT = "SUPPORTING_CONTEXT"
    NOT_RELEVANT = "NOT_RELEVANT"


class ResearchRelevanceContext(BaseModel):
    """Semantic target for judging FACT usefulness."""

    model_config = ConfigDict(extra="forbid")

    niche: str
    geography: str
    area: ResearchArea
    question_id: str
    question: str

    @field_validator("niche", "geography", "question_id", "question")
    @classmethod
    def required_string_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("field must not be blank")
        return _normalize_inline_whitespace(value)


class FactRelevanceDecision(BaseModel):
    """A relevance judgment for one immutable canonical FACT."""

    model_config = ConfigDict(extra="forbid")

    fact_id: str
    verdict: RelevanceVerdict
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(max_length=DEFAULT_MAX_RELEVANCE_RATIONALE_CHARS)

    @field_validator("fact_id", "rationale")
    @classmethod
    def required_string_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("field must not be blank")
        return _normalize_inline_whitespace(value)


class FactRelevanceEvaluator(Protocol):
    """Provider-neutral interface for question-relative FACT relevance."""

    def evaluate(
        self,
        context: ResearchRelevanceContext,
        facts: Sequence[FactEvidenceRecord],
    ) -> list[FactRelevanceDecision]:
        ...


class FactRelevanceError(Exception):
    """Base error for FACT relevance classification."""


class FactRelevanceInputError(FactRelevanceError, ValueError):
    """Raised for invalid relevance inputs or evaluator configuration."""


class FactRelevanceResponseError(FactRelevanceError):
    """Raised for provider/transport or malformed semantic responses."""


class _RawFactRelevanceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_key: str
    verdict: RelevanceVerdict
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(max_length=DEFAULT_MAX_RELEVANCE_RATIONALE_CHARS)

    @field_validator("item_key", "rationale")
    @classmethod
    def required_string_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("field must not be blank")
        return _normalize_inline_whitespace(value)


class _RawFactRelevanceResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decisions: list[_RawFactRelevanceItem] = Field(max_length=DEFAULT_MAX_RELEVANCE_FACTS)


def raw_fact_relevance_response_json_schema(
    *,
    max_facts: int = DEFAULT_MAX_RELEVANCE_FACTS,
    max_rationale_chars: int = DEFAULT_MAX_RELEVANCE_RATIONALE_CHARS,
) -> dict[str, Any]:
    """Return the raw relevance response JSON Schema derived from Pydantic."""

    schema = _RawFactRelevanceResponse.model_json_schema()
    schema["title"] = "RawFactRelevanceResponse"
    schema["properties"]["decisions"]["maxItems"] = max_facts
    raw_item_definition = schema.get("$defs", {}).get("_RawFactRelevanceItem")
    if isinstance(raw_item_definition, dict):
        properties = raw_item_definition.get("properties", {})
        if isinstance(properties, dict) and isinstance(properties.get("rationale"), dict):
            properties["rationale"]["maxLength"] = max_rationale_chars
    return schema


def validate_relevance_inputs(
    facts: Sequence[FactEvidenceRecord],
    *,
    max_facts: int = DEFAULT_MAX_RELEVANCE_FACTS,
) -> list[FactEvidenceRecord]:
    """Validate a bounded FACT batch before relevance evaluation."""

    if max_facts < 1:
        raise FactRelevanceInputError("max_facts must be at least 1")
    if max_facts > MAX_RELEVANCE_FACTS_UPPER_BOUND:
        raise FactRelevanceInputError("max_facts exceeds hard upper bound")

    fact_list = list(facts)
    if len(fact_list) > max_facts:
        raise FactRelevanceInputError("fact count exceeds max_facts")

    seen_fact_ids: set[str] = set()
    for fact in fact_list:
        if fact.id in seen_fact_ids:
            raise FactRelevanceInputError("fact IDs must be unique")
        seen_fact_ids.add(fact.id)

    return fact_list


def model_relevance_items(facts: Sequence[FactEvidenceRecord]) -> list[dict[str, str]]:
    """Build model-visible FACT items without exposing canonical fact IDs."""

    return [
        {
            "item_key": relevance_item_key_for_index(index),
            "claim": fact.claim,
            "evidence_text": fact.source.evidence_text,
            "source_url": str(fact.source.url),
        }
        for index, fact in enumerate(facts, start=1)
    ]


def relevance_item_key_for_index(index: int) -> str:
    if index < 1:
        raise ValueError("index must be positive")
    return f"{RELEVANCE_ITEM_KEY_PREFIX}_{index}"


def build_fact_relevance_decisions(
    context: ResearchRelevanceContext,
    facts: Sequence[FactEvidenceRecord],
    raw_payload: object,
    *,
    max_facts: int = DEFAULT_MAX_RELEVANCE_FACTS,
    max_rationale_chars: int = DEFAULT_MAX_RELEVANCE_RATIONALE_CHARS,
) -> list[FactRelevanceDecision]:
    """Validate raw model relevance judgments and map them to input fact IDs."""

    del context
    fact_list = validate_relevance_inputs(facts, max_facts=max_facts)
    if max_rationale_chars < 1:
        raise ValueError("max_rationale_chars must be at least 1")
    if not isinstance(raw_payload, dict):
        raise ValueError("raw relevance response must be an object")
    if "decisions" not in raw_payload:
        raise ValueError("raw relevance response is missing decisions")
    raw_decisions = raw_payload["decisions"]
    if not isinstance(raw_decisions, list):
        raise ValueError("raw relevance decisions must be a list")
    if len(raw_decisions) > max_facts:
        raise ValueError("raw relevance decisions exceed max_facts")
    if len(raw_decisions) != len(fact_list):
        raise ValueError("raw relevance decision count does not match facts")

    expected_keys = [relevance_item_key_for_index(index) for index in range(1, len(fact_list) + 1)]
    expected_key_set = set(expected_keys)
    parsed_by_key: dict[str, _RawFactRelevanceItem] = {}
    for raw_item in raw_decisions:
        raw_decision = _validate_raw_relevance_item(
            raw_item,
            max_rationale_chars=max_rationale_chars,
        )
        if raw_decision.item_key not in expected_key_set:
            raise ValueError("raw relevance decision contains unknown item_key")
        if raw_decision.item_key in parsed_by_key:
            raise ValueError("raw relevance decision contains duplicate item_key")
        parsed_by_key[raw_decision.item_key] = raw_decision

    if set(parsed_by_key) != expected_key_set:
        raise ValueError("raw relevance response omitted an item_key")

    return [
        FactRelevanceDecision(
            fact_id=fact.id,
            verdict=parsed_by_key[item_key].verdict,
            confidence=parsed_by_key[item_key].confidence,
            rationale=parsed_by_key[item_key].rationale,
        )
        for item_key, fact in zip(expected_keys, fact_list, strict=True)
    ]


def _validate_raw_relevance_item(
    raw_item: object,
    *,
    max_rationale_chars: int,
) -> _RawFactRelevanceItem:
    if not isinstance(raw_item, dict):
        raise ValueError("raw relevance item must be an object")
    try:
        raw_result = _RawFactRelevanceItem.model_validate(raw_item)
    except ValidationError as exc:
        raise ValueError("raw relevance item is invalid") from exc
    if len(raw_result.rationale) > max_rationale_chars:
        raise ValueError("raw relevance rationale exceeds max_rationale_chars")
    return raw_result


def _normalize_inline_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()
