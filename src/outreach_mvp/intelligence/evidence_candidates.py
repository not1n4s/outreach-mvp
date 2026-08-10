"""Untrusted, exactly grounded evidence candidates extracted from passages."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from outreach_mvp.research.passages import ResearchPassage


DEFAULT_MAX_CANDIDATES = 8
DEFAULT_MAX_CLAIM_CHARS = 500
DEFAULT_MAX_SUPPORTING_TEXT_CHARS = 1_500
CANDIDATE_ID_VERSION = "evidence-candidate-v1"
CANDIDATE_ID_PREFIX = "candidate"
CANDIDATE_ID_DIGEST_CHARS = 24


class EvidenceCandidate(BaseModel):
    """A model-proposed claim grounded to an exact passage substring.

    Evidence candidates are untrusted model outputs after deterministic quote
    grounding. They are not FACT records, INFERENCE records, or source evidence.
    Later semantic verification and promotion decide whether a candidate becomes
    an EvidenceRecord.
    """

    model_config = ConfigDict(extra="forbid")

    candidate_id: str = Field(max_length=64)
    passage_id: str = Field(max_length=128)
    claim: str = Field(max_length=DEFAULT_MAX_CLAIM_CHARS)
    supporting_text: str = Field(max_length=DEFAULT_MAX_SUPPORTING_TEXT_CHARS)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("candidate_id", "passage_id", "claim")
    @classmethod
    def required_string_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("field must not be blank")
        return _normalize_inline_whitespace(value)

    @field_validator("supporting_text")
    @classmethod
    def supporting_text_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("supporting_text must not be blank")
        return value


class EvidenceCandidateExtractor(Protocol):
    """Provider-neutral interface for extracting passage-level candidates."""

    def extract(self, passage: ResearchPassage) -> list[EvidenceCandidate]:
        ...


class EvidenceCandidateExtractionError(Exception):
    """Base error for model-assisted evidence candidate extraction."""


class _RawEvidenceCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str = Field(max_length=DEFAULT_MAX_CLAIM_CHARS)
    supporting_text: str = Field(max_length=DEFAULT_MAX_SUPPORTING_TEXT_CHARS)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("claim", mode="before")
    @classmethod
    def normalize_claim(cls, value: object) -> object:
        if isinstance(value, str):
            return _normalize_inline_whitespace(value)
        return value

    @field_validator("claim", "supporting_text")
    @classmethod
    def required_text_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("field must not be blank")
        return value


class _RawEvidenceCandidateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidates: list[_RawEvidenceCandidate] = Field(
        max_length=DEFAULT_MAX_CANDIDATES,
    )


def raw_evidence_candidate_response_json_schema(
    *,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    max_claim_chars: int = DEFAULT_MAX_CLAIM_CHARS,
    max_supporting_text_chars: int = DEFAULT_MAX_SUPPORTING_TEXT_CHARS,
) -> dict[str, Any]:
    """Return the raw model response JSON Schema derived from Pydantic."""

    schema = _RawEvidenceCandidateResponse.model_json_schema()
    schema["title"] = "RawEvidenceCandidateResponse"
    schema["properties"]["candidates"]["maxItems"] = max_candidates
    raw_candidate_definition = schema.get("$defs", {}).get("_RawEvidenceCandidate")
    if isinstance(raw_candidate_definition, dict):
        properties = raw_candidate_definition.get("properties", {})
        if isinstance(properties, dict):
            if isinstance(properties.get("claim"), dict):
                properties["claim"]["maxLength"] = max_claim_chars
            if isinstance(properties.get("supporting_text"), dict):
                properties["supporting_text"]["maxLength"] = max_supporting_text_chars
    return schema


def build_evidence_candidates(
    passage: ResearchPassage,
    raw_payload: object,
    *,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    max_claim_chars: int = DEFAULT_MAX_CLAIM_CHARS,
    max_supporting_text_chars: int = DEFAULT_MAX_SUPPORTING_TEXT_CHARS,
) -> list[EvidenceCandidate]:
    """Validate and ground raw model output against one source passage.

    Bad individual candidates are discarded. The response root must still be a
    structured object with a ``candidates`` list; callers should raise their own
    provider-specific response error when this function raises ``ValueError``.
    """

    if max_candidates < 0:
        raise ValueError("max_candidates must be non-negative")
    if max_claim_chars < 1:
        raise ValueError("max_claim_chars must be at least 1")
    if max_supporting_text_chars < 1:
        raise ValueError("max_supporting_text_chars must be at least 1")
    if not isinstance(raw_payload, dict):
        raise ValueError("raw candidate response must be an object")
    if "candidates" not in raw_payload:
        raise ValueError("raw candidate response is missing candidates")
    raw_candidates = raw_payload["candidates"]
    if not isinstance(raw_candidates, list):
        raise ValueError("raw candidates must be a list")
    if len(raw_candidates) > max_candidates:
        raise ValueError("raw candidates exceed max_candidates")

    accepted: list[EvidenceCandidate] = []
    seen: set[tuple[str, str]] = set()
    for raw_item in raw_candidates:
        raw_candidate = _validate_raw_candidate(
            raw_item,
            max_claim_chars=max_claim_chars,
            max_supporting_text_chars=max_supporting_text_chars,
        )
        if raw_candidate is None:
            continue
        if raw_candidate.supporting_text not in passage.text:
            continue

        key = (raw_candidate.claim, raw_candidate.supporting_text)
        if key in seen:
            continue
        seen.add(key)

        candidate = EvidenceCandidate(
            candidate_id=candidate_id_for(
                passage_id=passage.passage_id,
                claim=raw_candidate.claim,
                supporting_text=raw_candidate.supporting_text,
            ),
            passage_id=passage.passage_id,
            claim=raw_candidate.claim,
            supporting_text=raw_candidate.supporting_text,
            confidence=raw_candidate.confidence,
        )
        accepted.append(candidate)

    return accepted


def candidate_id_for(
    *,
    passage_id: str,
    claim: str,
    supporting_text: str,
) -> str:
    """Generate a deterministic candidate ID from stable candidate content."""

    digest = hashlib.sha256()
    digest.update(CANDIDATE_ID_VERSION.encode("ascii"))
    digest.update(b"\n")
    digest.update(passage_id.encode("utf-8"))
    digest.update(b"\n")
    digest.update(_normalize_inline_whitespace(claim).encode("utf-8"))
    digest.update(b"\n")
    digest.update(supporting_text.encode("utf-8"))
    return f"{CANDIDATE_ID_PREFIX}_{digest.hexdigest()[:CANDIDATE_ID_DIGEST_CHARS]}"


def _validate_raw_candidate(
    raw_item: object,
    *,
    max_claim_chars: int,
    max_supporting_text_chars: int,
) -> _RawEvidenceCandidate | None:
    if not isinstance(raw_item, dict):
        return None
    try:
        candidate = _RawEvidenceCandidate.model_validate(raw_item)
    except ValidationError:
        return None
    if len(candidate.claim) > max_claim_chars:
        return None
    if len(candidate.supporting_text) > max_supporting_text_chars:
        return None
    return candidate


def _normalize_inline_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()
