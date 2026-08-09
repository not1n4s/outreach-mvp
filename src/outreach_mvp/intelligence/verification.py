"""Semantic verification contracts for grounded evidence candidates."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
import re
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from outreach_mvp.intelligence.evidence_candidates import (
    DEFAULT_MAX_CANDIDATES,
    EvidenceCandidate,
)
from outreach_mvp.research.passages import ResearchPassage


DEFAULT_MAX_VERIFICATION_CANDIDATES = DEFAULT_MAX_CANDIDATES
DEFAULT_MAX_RATIONALE_CHARS = 500
MODEL_ITEM_KEY_PREFIX = "item"


class VerificationVerdict(StrEnum):
    """Semantic classification of a candidate claim against its quote."""

    SUPPORTED_FACT = "SUPPORTED_FACT"
    INFERENCE_OR_OVERREACH = "INFERENCE_OR_OVERREACH"
    REJECT = "REJECT"


class CandidateVerificationResult(BaseModel):
    """A semantic verdict for one grounded but still untrusted candidate."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str = Field(max_length=64)
    passage_id: str = Field(max_length=128)
    verdict: VerificationVerdict
    rationale: str = Field(max_length=DEFAULT_MAX_RATIONALE_CHARS)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("candidate_id", "passage_id", "rationale")
    @classmethod
    def required_string_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("field must not be blank")
        return _normalize_inline_whitespace(value)


class EvidenceCandidateVerifier(Protocol):
    """Provider-neutral interface for semantic candidate verification."""

    def verify(
        self,
        passage: ResearchPassage,
        candidates: Sequence[EvidenceCandidate],
    ) -> list[CandidateVerificationResult]:
        ...


class EvidenceVerificationError(Exception):
    """Base error for evidence candidate semantic verification."""


class EvidenceVerificationInputError(EvidenceVerificationError, ValueError):
    """Raised when supplied candidates no longer match their source passage."""


class _RawVerificationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_key: str
    verdict: VerificationVerdict
    rationale: str = Field(max_length=DEFAULT_MAX_RATIONALE_CHARS)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("item_key", "rationale")
    @classmethod
    def required_string_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("field must not be blank")
        return _normalize_inline_whitespace(value)


class _RawVerificationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    results: list[_RawVerificationItem] = Field(
        max_length=DEFAULT_MAX_VERIFICATION_CANDIDATES,
    )


def raw_verification_response_json_schema(
    *,
    max_candidates: int = DEFAULT_MAX_VERIFICATION_CANDIDATES,
    max_rationale_chars: int = DEFAULT_MAX_RATIONALE_CHARS,
) -> dict[str, Any]:
    """Return the raw verifier response JSON Schema derived from Pydantic."""

    schema = _RawVerificationResponse.model_json_schema()
    schema["title"] = "RawVerificationResponse"
    schema["properties"]["results"]["maxItems"] = max_candidates
    raw_item_definition = schema.get("$defs", {}).get("_RawVerificationItem")
    if isinstance(raw_item_definition, dict):
        properties = raw_item_definition.get("properties", {})
        if isinstance(properties, dict) and isinstance(properties.get("rationale"), dict):
            properties["rationale"]["maxLength"] = max_rationale_chars
    return schema


def validate_verification_inputs(
    passage: ResearchPassage,
    candidates: Sequence[EvidenceCandidate],
    *,
    max_candidates: int = DEFAULT_MAX_VERIFICATION_CANDIDATES,
) -> list[EvidenceCandidate]:
    """Validate candidate provenance before any model call."""

    if max_candidates < 0:
        raise EvidenceVerificationInputError("max_candidates must be non-negative")

    candidate_list = list(candidates)
    if len(candidate_list) > max_candidates:
        raise EvidenceVerificationInputError("candidate count exceeds max_candidates")

    seen_candidate_ids: set[str] = set()
    for candidate in candidate_list:
        if candidate.candidate_id in seen_candidate_ids:
            raise EvidenceVerificationInputError("candidate IDs must be unique")
        seen_candidate_ids.add(candidate.candidate_id)

        if candidate.passage_id != passage.passage_id:
            raise EvidenceVerificationInputError("candidate passage_id does not match passage")
        if candidate.supporting_text not in passage.text:
            raise EvidenceVerificationInputError(
                "candidate supporting_text is not an exact passage substring"
            )

    return candidate_list


def model_verification_items(
    candidates: Sequence[EvidenceCandidate],
) -> list[dict[str, str]]:
    """Build model-visible items without exposing canonical candidate IDs."""

    return [
        {
            "item_key": item_key_for_index(index),
            "claim": candidate.claim,
            "supporting_text": candidate.supporting_text,
        }
        for index, candidate in enumerate(candidates, start=1)
    ]


def item_key_for_index(index: int) -> str:
    if index < 1:
        raise ValueError("index must be positive")
    return f"{MODEL_ITEM_KEY_PREFIX}_{index}"


def build_verification_results(
    passage: ResearchPassage,
    candidates: Sequence[EvidenceCandidate],
    raw_payload: object,
    *,
    max_candidates: int = DEFAULT_MAX_VERIFICATION_CANDIDATES,
    max_rationale_chars: int = DEFAULT_MAX_RATIONALE_CHARS,
) -> list[CandidateVerificationResult]:
    """Validate raw model classifications and map them back to input IDs."""

    candidate_list = validate_verification_inputs(
        passage,
        candidates,
        max_candidates=max_candidates,
    )
    if max_rationale_chars < 1:
        raise ValueError("max_rationale_chars must be at least 1")
    if not isinstance(raw_payload, dict):
        raise ValueError("raw verification response must be an object")
    if "results" not in raw_payload:
        raise ValueError("raw verification response is missing results")
    raw_results = raw_payload["results"]
    if not isinstance(raw_results, list):
        raise ValueError("raw verification results must be a list")
    if len(raw_results) > max_candidates:
        raise ValueError("raw verification results exceed max_candidates")
    if len(raw_results) != len(candidate_list):
        raise ValueError("raw verification result count does not match candidates")

    expected_keys = [item_key_for_index(index) for index in range(1, len(candidate_list) + 1)]
    expected_key_set = set(expected_keys)
    parsed_by_key: dict[str, _RawVerificationItem] = {}
    for raw_item in raw_results:
        raw_result = _validate_raw_verification_item(
            raw_item,
            max_rationale_chars=max_rationale_chars,
        )
        if raw_result.item_key not in expected_key_set:
            raise ValueError("raw verification result contains unknown item_key")
        if raw_result.item_key in parsed_by_key:
            raise ValueError("raw verification result contains duplicate item_key")
        parsed_by_key[raw_result.item_key] = raw_result

    if set(parsed_by_key) != expected_key_set:
        raise ValueError("raw verification response omitted an item_key")

    return [
        CandidateVerificationResult(
            candidate_id=candidate.candidate_id,
            passage_id=passage.passage_id,
            verdict=parsed_by_key[item_key].verdict,
            rationale=parsed_by_key[item_key].rationale,
            confidence=parsed_by_key[item_key].confidence,
        )
        for item_key, candidate in zip(expected_keys, candidate_list, strict=True)
    ]


def _validate_raw_verification_item(
    raw_item: object,
    *,
    max_rationale_chars: int,
) -> _RawVerificationItem:
    if not isinstance(raw_item, dict):
        raise ValueError("raw verification item must be an object")
    try:
        raw_result = _RawVerificationItem.model_validate(raw_item)
    except ValidationError as exc:
        raise ValueError("raw verification item is invalid") from exc
    if len(raw_result.rationale) > max_rationale_chars:
        raise ValueError("raw verification rationale exceeds max_rationale_chars")
    return raw_result


def _normalize_inline_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()
