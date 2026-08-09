"""Deterministic passage segmentation for extracted research documents."""

from __future__ import annotations

import hashlib
import re
from typing import Annotated, Protocol

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, StringConstraints
from pydantic import field_validator, model_validator

from outreach_mvp.research.extraction import ExtractedDocument


DEFAULT_TARGET_CHARS = 2_500
DEFAULT_MAX_CHARS = 3_500
DEFAULT_OVERLAP_CHARS = 250
PASSAGE_ID_PREFIX = "passage"
PASSAGE_ID_DIGEST_CHARS = 24

NonEmptyStr = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, pattern=r"\S"),
]


class ResearchPassage(BaseModel):
    """A bounded, provenance-preserving source text passage."""

    model_config = ConfigDict(extra="forbid")

    passage_id: NonEmptyStr
    source_url: AnyHttpUrl
    source_title: str | None = None
    text: str
    ordinal: int = Field(ge=1)
    start_char: int = Field(ge=0)
    end_char: int
    source_content_type: NonEmptyStr
    source_character_count: int = Field(ge=0)

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("text must not be blank")
        return value

    @model_validator(mode="after")
    def offsets_must_match_text_span(self) -> ResearchPassage:
        if self.end_char <= self.start_char:
            raise ValueError("end_char must be greater than start_char")
        if len(self.text) != self.end_char - self.start_char:
            raise ValueError("len(text) must equal end_char - start_char")
        if self.end_char > self.source_character_count:
            raise ValueError("end_char must be less than or equal to source_character_count")
        return self


class PassageSegmenter(Protocol):
    """Provider-neutral interface for segmenting extracted documents."""

    def segment(self, document: ExtractedDocument) -> list[ResearchPassage]:
        ...


class PassageSegmentationError(Exception):
    """Base error for deterministic passage segmentation failures."""


class InvalidPassageConfigurationError(PassageSegmentationError, ValueError):
    """Raised when passage segmenter configuration is invalid."""


class BasicPassageSegmenter:
    """Deterministic character-based passage segmenter."""

    def __init__(
        self,
        *,
        target_chars: int = DEFAULT_TARGET_CHARS,
        max_chars: int = DEFAULT_MAX_CHARS,
        overlap_chars: int = DEFAULT_OVERLAP_CHARS,
    ) -> None:
        if target_chars <= 0:
            raise InvalidPassageConfigurationError("target_chars must be positive")
        if max_chars < target_chars:
            raise InvalidPassageConfigurationError(
                "max_chars must be greater than or equal to target_chars"
            )
        if overlap_chars < 0:
            raise InvalidPassageConfigurationError("overlap_chars must be non-negative")
        if overlap_chars >= target_chars:
            raise InvalidPassageConfigurationError("overlap_chars must be less than target_chars")

        self.target_chars = target_chars
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    def segment(self, document: ExtractedDocument) -> list[ResearchPassage]:
        text = document.text
        if len(text) <= self.max_chars:
            return [self._build_passage(document, ordinal=1, start=0, end=len(text))]

        spans: list[tuple[int, int]] = []
        start = 0
        previous_start = -1
        while start < len(text):
            end, next_start = self._next_span(text, start)
            if end <= start:
                end = min(len(text), start + self.max_chars)
                next_start = end

            spans.append((start, end))
            if next_start >= len(text):
                break

            overlapped_start = self._overlap_start(text, start, end, next_start)
            if overlapped_start <= previous_start or overlapped_start <= start:
                overlapped_start = next_start
            previous_start = start
            start = overlapped_start

        return [
            self._build_passage(document, ordinal=ordinal, start=start, end=end)
            for ordinal, (start, end) in enumerate(spans, start=1)
        ]

    def _next_span(self, text: str, start: int) -> tuple[int, int]:
        remaining = len(text) - start
        if remaining <= self.max_chars:
            return len(text), len(text)

        target = min(len(text), start + self.target_chars)
        max_end = min(len(text), start + self.max_chars)
        min_reasonable_end = min(target, start + max(1, self.target_chars // 2))

        for finder in (
            _find_paragraph_boundary,
            _find_newline_boundary,
            _find_sentence_boundary,
            _find_whitespace_boundary,
        ):
            boundary = finder(text, start, target, max_end, min_reasonable_end)
            if boundary is not None:
                return boundary

        return max_end, max_end

    def _overlap_start(
        self,
        text: str,
        current_start: int,
        current_end: int,
        next_start: int,
    ) -> int:
        del current_start
        if self.overlap_chars == 0:
            return next_start

        desired = max(0, current_end - self.overlap_chars)
        if desired >= next_start:
            return next_start

        boundary = _find_start_boundary_at_or_after(text, desired, next_start)
        if boundary is not None and boundary < next_start:
            return boundary
        return desired

    def _build_passage(
        self,
        document: ExtractedDocument,
        *,
        ordinal: int,
        start: int,
        end: int,
    ) -> ResearchPassage:
        passage_text = document.text[start:end]
        return ResearchPassage(
            passage_id=_passage_id(document.source_url, start, end, passage_text),
            source_url=document.source_url,
            source_title=document.title,
            text=passage_text,
            ordinal=ordinal,
            start_char=start,
            end_char=end,
            source_content_type=document.source_content_type,
            source_character_count=document.character_count,
        )


def _passage_id(source_url: object, start: int, end: int, text: str) -> str:
    digest = hashlib.sha256()
    digest.update(b"research-passage-v1\n")
    digest.update(str(source_url).encode("utf-8"))
    digest.update(b"\n")
    digest.update(str(start).encode("ascii"))
    digest.update(b":")
    digest.update(str(end).encode("ascii"))
    digest.update(b"\n")
    digest.update(text.encode("utf-8"))
    return f"{PASSAGE_ID_PREFIX}_{digest.hexdigest()[:PASSAGE_ID_DIGEST_CHARS]}"


def _find_paragraph_boundary(
    text: str,
    start: int,
    target: int,
    max_end: int,
    min_reasonable_end: int,
) -> tuple[int, int] | None:
    return _find_separator_boundary(text, "\n\n", start, target, max_end, min_reasonable_end)


def _find_newline_boundary(
    text: str,
    start: int,
    target: int,
    max_end: int,
    min_reasonable_end: int,
) -> tuple[int, int] | None:
    return _find_separator_boundary(text, "\n", start, target, max_end, min_reasonable_end)


def _find_separator_boundary(
    text: str,
    separator: str,
    start: int,
    target: int,
    max_end: int,
    min_reasonable_end: int,
) -> tuple[int, int] | None:
    after = text.find(separator, target, max_end + 1)
    if after > start:
        return after, after

    before = text.rfind(separator, min_reasonable_end, target + 1)
    if before > start:
        return before, before
    return None


def _find_sentence_boundary(
    text: str,
    start: int,
    target: int,
    max_end: int,
    min_reasonable_end: int,
) -> tuple[int, int] | None:
    after = _first_sentence_end(text, target, max_end)
    if after is not None and after > start:
        return after, after

    before = _last_sentence_end(text, min_reasonable_end, target)
    if before is not None and before > start:
        return before, before
    return None


def _first_sentence_end(text: str, start: int, max_end: int) -> int | None:
    for match in re.finditer(r"[.!?][\"')\]]*(?=\s|$)", text[start:max_end]):
        return start + match.end()
    return None


def _last_sentence_end(text: str, start: int, max_end: int) -> int | None:
    end: int | None = None
    for match in re.finditer(r"[.!?][\"')\]]*(?=\s|$)", text[start:max_end]):
        end = start + match.end()
    return end


def _find_whitespace_boundary(
    text: str,
    start: int,
    target: int,
    max_end: int,
    min_reasonable_end: int,
) -> tuple[int, int] | None:
    after = _first_whitespace(text, target, max_end)
    if after is not None and after > start:
        return after, after

    before = _last_whitespace(text, min_reasonable_end, target)
    if before is not None and before > start:
        return before, before
    return None


def _first_whitespace(text: str, start: int, max_end: int) -> int | None:
    for index in range(start, max_end):
        if text[index].isspace():
            return index
    return None


def _last_whitespace(text: str, start: int, max_end: int) -> int | None:
    for index in range(max_end - 1, start - 1, -1):
        if text[index].isspace():
            return index
    return None


def _find_start_boundary_at_or_after(text: str, desired: int, limit: int) -> int | None:
    if desired <= 0:
        return 0
    for index in range(desired, limit):
        previous = text[index - 1]
        current = text[index]
        if previous.isspace() and not current.isspace():
            return index
    return None
