"""Provider-neutral research acquisition contracts."""

from __future__ import annotations

from typing import Annotated, Protocol

from pydantic import AnyHttpUrl, AwareDatetime, BaseModel, ConfigDict, Field
from pydantic import StringConstraints, field_validator


NonEmptyStr = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, pattern=r"\S"),
]

SUPPORTED_TEXT_CONTENT_TYPES = frozenset(
    {
        "text/html",
        "text/plain",
        "application/xhtml+xml",
    }
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchRequest(_StrictModel):
    query: NonEmptyStr
    max_results: int = Field(default=10, ge=1, le=50)


class SearchResult(_StrictModel):
    title: NonEmptyStr
    url: AnyHttpUrl
    snippet: str | None = None
    rank: int = Field(ge=1)
    provider: NonEmptyStr


class SearchProvider(Protocol):
    def search(self, request: SearchRequest) -> list[SearchResult]:
        ...


class RetrievedPage(_StrictModel):
    requested_url: AnyHttpUrl
    final_url: AnyHttpUrl
    status_code: int = Field(ge=200, le=299)
    content_type: NonEmptyStr
    retrieved_at: AwareDatetime
    body: str
    byte_count: int = Field(ge=0)

    @field_validator("content_type")
    @classmethod
    def content_type_must_be_supported(cls, value: str) -> str:
        content_type = normalize_content_type(value)
        if content_type not in SUPPORTED_TEXT_CONTENT_TYPES:
            raise ValueError(f"unsupported content_type: {content_type}")
        return value


class PageFetcher(Protocol):
    def fetch(self, url: str) -> RetrievedPage:
        ...


def normalize_content_type(value: str) -> str:
    return value.split(";", 1)[0].strip().lower()
