from __future__ import annotations

from datetime import datetime, timezone

from pydantic import ValidationError
import pytest

from outreach_mvp.research.contract import (
    RetrievedPage,
    SearchRequest,
    SearchResult,
)


RETRIEVED_AT = datetime(2026, 8, 10, 10, 0, tzinfo=timezone.utc)


def test_valid_search_request_passes() -> None:
    request = SearchRequest(query="HVAC industry economics", max_results=5)

    assert request.query == "HVAC industry economics"
    assert request.max_results == 5


def test_blank_query_fails() -> None:
    with pytest.raises(ValidationError):
        SearchRequest(query=" ")


def test_max_results_below_one_fails() -> None:
    with pytest.raises(ValidationError):
        SearchRequest(query="HVAC", max_results=0)


def test_max_results_above_limit_fails() -> None:
    with pytest.raises(ValidationError):
        SearchRequest(query="HVAC", max_results=51)


def test_unknown_search_request_field_fails() -> None:
    with pytest.raises(ValidationError):
        SearchRequest(query="HVAC", niche="HVAC")


def test_valid_search_result_passes() -> None:
    result = SearchResult(
        title="Synthetic result",
        url="https://example.test/research",
        snippet="Synthetic metadata only.",
        rank=1,
        provider="test_provider",
    )

    assert result.rank == 1


def test_invalid_search_result_url_scheme_fails() -> None:
    with pytest.raises(ValidationError):
        SearchResult(
            title="Synthetic result",
            url="ftp://example.test/research",
            rank=1,
            provider="test_provider",
        )


def test_blank_title_fails() -> None:
    with pytest.raises(ValidationError):
        SearchResult(
            title=" ",
            url="https://example.test/research",
            rank=1,
            provider="test_provider",
        )


def test_invalid_rank_fails() -> None:
    with pytest.raises(ValidationError):
        SearchResult(
            title="Synthetic result",
            url="https://example.test/research",
            rank=0,
            provider="test_provider",
        )


def test_blank_provider_fails() -> None:
    with pytest.raises(ValidationError):
        SearchResult(
            title="Synthetic result",
            url="https://example.test/research",
            rank=1,
            provider=" ",
        )


def test_valid_retrieved_page_passes() -> None:
    page = RetrievedPage(
        requested_url="https://example.test/input",
        final_url="https://example.test/final",
        status_code=200,
        content_type="text/html; charset=utf-8",
        retrieved_at=RETRIEVED_AT,
        body="<html>synthetic</html>",
        byte_count=22,
    )

    assert page.status_code == 200


def test_non_http_requested_url_fails() -> None:
    with pytest.raises(ValidationError):
        RetrievedPage(
            requested_url="file:///tmp/page.html",
            final_url="https://example.test/final",
            status_code=200,
            content_type="text/html",
            retrieved_at=RETRIEVED_AT,
            body="synthetic",
            byte_count=9,
        )


def test_non_http_final_url_fails() -> None:
    with pytest.raises(ValidationError):
        RetrievedPage(
            requested_url="https://example.test/input",
            final_url="ftp://example.test/final",
            status_code=200,
            content_type="text/html",
            retrieved_at=RETRIEVED_AT,
            body="synthetic",
            byte_count=9,
        )


def test_naive_retrieved_at_fails() -> None:
    with pytest.raises(ValidationError):
        RetrievedPage(
            requested_url="https://example.test/input",
            final_url="https://example.test/final",
            status_code=200,
            content_type="text/html",
            retrieved_at=datetime(2026, 8, 10, 10, 0),
            body="synthetic",
            byte_count=9,
        )


def test_negative_byte_count_fails() -> None:
    with pytest.raises(ValidationError):
        RetrievedPage(
            requested_url="https://example.test/input",
            final_url="https://example.test/final",
            status_code=200,
            content_type="text/html",
            retrieved_at=RETRIEVED_AT,
            body="synthetic",
            byte_count=-1,
        )


@pytest.mark.parametrize("content_type", [" ", "application/json"])
def test_unsupported_or_blank_content_type_fails(content_type: str) -> None:
    with pytest.raises(ValidationError):
        RetrievedPage(
            requested_url="https://example.test/input",
            final_url="https://example.test/final",
            status_code=200,
            content_type=content_type,
            retrieved_at=RETRIEVED_AT,
            body="synthetic",
            byte_count=9,
        )
