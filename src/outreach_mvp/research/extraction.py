"""Deterministic textual content extraction from retrieved research pages."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from html.parser import HTMLParser
import re
from typing import Annotated, Protocol

from pydantic import AnyHttpUrl, AwareDatetime, BaseModel, ConfigDict, Field
from pydantic import StringConstraints, field_validator, model_validator

from outreach_mvp.research.contract import (
    RetrievedPage,
    SUPPORTED_TEXT_CONTENT_TYPES,
    normalize_content_type,
)


DEFAULT_MAX_EXTRACTED_CHARACTERS = 250_000

NonEmptyStr = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, pattern=r"\S"),
]


class ExtractedDocument(BaseModel):
    """Cleaned research material extracted from a retrieved page."""

    model_config = ConfigDict(extra="forbid")

    source_url: AnyHttpUrl
    title: str | None = None
    text: NonEmptyStr
    extracted_at: AwareDatetime
    source_content_type: NonEmptyStr
    character_count: int = Field(ge=0)

    @field_validator("title", mode="before")
    @classmethod
    def normalize_optional_title(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str):
            normalized = _normalize_inline_whitespace(value)
            return normalized or None
        return value

    @field_validator("text", mode="before")
    @classmethod
    def normalize_text(cls, value: object) -> object:
        if isinstance(value, str):
            return _normalize_text(value)
        return value

    @field_validator("source_content_type", mode="before")
    @classmethod
    def normalize_source_content_type(cls, value: object) -> object:
        if isinstance(value, str):
            return normalize_content_type(value)
        return value

    @model_validator(mode="after")
    def character_count_must_match_text(self) -> ExtractedDocument:
        if self.character_count != len(self.text):
            raise ValueError("character_count must equal len(text)")
        return self


class ContentExtractor(Protocol):
    """Provider-neutral interface for turning retrieved pages into documents."""

    def extract(self, page: RetrievedPage) -> ExtractedDocument:
        ...


class ContentExtractionError(Exception):
    """Base error for deterministic content extraction failures."""


class EmptyExtractedContentError(ContentExtractionError):
    """Raised when supported input contains no useful textual content."""


class UnsupportedExtractionContentTypeError(ContentExtractionError):
    """Raised when a page content type is unsupported for extraction."""

    def __init__(self, content_type: str) -> None:
        self.content_type = content_type
        super().__init__(f"Unsupported extraction content type: {content_type}")


class BasicContentExtractor:
    """Deterministic stdlib extractor for plain text and basic HTML/XHTML."""

    def __init__(
        self,
        *,
        clock: Callable[[], datetime] | None = None,
        max_extracted_characters: int = DEFAULT_MAX_EXTRACTED_CHARACTERS,
    ) -> None:
        if max_extracted_characters < 1:
            raise ValueError("max_extracted_characters must be at least 1")
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._max_extracted_characters = max_extracted_characters

    def extract(self, page: RetrievedPage) -> ExtractedDocument:
        content_type = normalize_content_type(page.content_type)
        if content_type not in SUPPORTED_TEXT_CONTENT_TYPES:
            raise UnsupportedExtractionContentTypeError(page.content_type)

        title: str | None = None
        if content_type == "text/plain":
            text = _normalize_text(page.body)
        elif content_type in {"text/html", "application/xhtml+xml"}:
            parser = _VisibleTextHTMLParser()
            parser.feed(page.body)
            parser.close()
            title = parser.title
            text = _normalize_text(parser.visible_text)
        else:
            raise UnsupportedExtractionContentTypeError(page.content_type)

        text = _truncate_text(text, self._max_extracted_characters)
        if not text:
            raise EmptyExtractedContentError("Extracted content is empty")

        return ExtractedDocument(
            source_url=page.final_url,
            title=title,
            text=text,
            extracted_at=self._clock(),
            source_content_type=content_type,
            character_count=len(text),
        )


class _VisibleTextHTMLParser(HTMLParser):
    _IGNORED_ELEMENTS = {"script", "style", "noscript", "template", "svg"}
    _BLOCK_ELEMENTS = {
        "address",
        "article",
        "aside",
        "blockquote",
        "body",
        "caption",
        "dd",
        "details",
        "dialog",
        "div",
        "dl",
        "dt",
        "fieldset",
        "figcaption",
        "figure",
        "footer",
        "form",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "tbody",
        "tfoot",
        "thead",
        "tr",
        "ul",
    }
    _SPACE_ELEMENTS = {"td", "th"}
    _LINE_BREAK_ELEMENTS = {"br"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._all_parts: list[str] = []
        self._body_parts: list[str] = []
        self._title_parts: list[str] = []
        self._ignored_depth = 0
        self._title_depth = 0
        self._head_depth = 0
        self._body_depth = 0
        self._body_seen = False
        self.title: str | None = None

    @property
    def visible_text(self) -> str:
        parts = self._body_parts if self._body_seen else self._all_parts
        return "".join(parts)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        self._handle_start(tag.lower())

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        normalized_tag = tag.lower()
        if normalized_tag in self._LINE_BREAK_ELEMENTS:
            self._append_visible("\n")
        elif normalized_tag in self._BLOCK_ELEMENTS:
            self._append_visible("\n")
        elif normalized_tag in self._SPACE_ELEMENTS:
            self._append_visible(" ")

    def handle_endtag(self, tag: str) -> None:
        normalized_tag = tag.lower()
        if normalized_tag in self._IGNORED_ELEMENTS and self._ignored_depth:
            self._ignored_depth -= 1
            return
        if normalized_tag == "title" and self._title_depth:
            self._title_depth -= 1
            if self._title_depth == 0:
                self._capture_title()
            return
        if normalized_tag == "head" and self._head_depth:
            self._head_depth -= 1
            return
        if normalized_tag == "body" and self._body_depth:
            self._append_visible("\n")
            self._body_depth -= 1
            return
        if normalized_tag in self._BLOCK_ELEMENTS:
            self._append_visible("\n")
        elif normalized_tag in self._SPACE_ELEMENTS:
            self._append_visible(" ")

    def handle_data(self, data: str) -> None:
        if self._ignored_depth:
            return
        if self._title_depth:
            self._title_parts.append(data)
            return
        if self._head_depth:
            return
        self._append_visible(data)

    def close(self) -> None:
        super().close()
        if self._title_depth:
            self._capture_title()
            self._title_depth = 0

    def _handle_start(self, tag: str) -> None:
        if tag in self._IGNORED_ELEMENTS:
            self._ignored_depth += 1
            return
        if self._ignored_depth:
            return
        if tag == "head":
            self._head_depth += 1
            return
        if tag == "title":
            self._title_depth += 1
            self._title_parts = []
            return
        if tag == "body":
            self._body_seen = True
            self._body_depth += 1
        if tag in self._LINE_BREAK_ELEMENTS:
            self._append_visible("\n")
        elif tag in self._BLOCK_ELEMENTS:
            self._append_visible("\n")
        elif tag in self._SPACE_ELEMENTS:
            self._append_visible(" ")

    def _append_visible(self, value: str) -> None:
        self._all_parts.append(value)
        if self._body_depth:
            self._body_parts.append(value)

    def _capture_title(self) -> None:
        candidate = _normalize_inline_whitespace("".join(self._title_parts))
        if candidate and self.title is None:
            self.title = candidate
        self._title_parts = []


def _truncate_text(text: str, max_characters: int) -> str:
    if len(text) <= max_characters:
        return text
    return text[:max_characters].strip()


def _normalize_inline_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _normalize_text(value: str) -> str:
    normalized = value.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t\f\v]+", " ", normalized)
    normalized = re.sub(r" *\n *", "\n", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()
