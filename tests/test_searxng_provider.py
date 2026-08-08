from __future__ import annotations

from collections.abc import Callable

import httpx
import pytest

from outreach_mvp.config import load_config
from outreach_mvp.research.contract import SearchRequest, SearchResult
from outreach_mvp.research.searxng import (
    InvalidSearXNGBaseUrlError,
    SearXNGHttpStatusError,
    SearXNGResponseError,
    SearXNGSearchProvider,
    SearXNGTimeoutError,
    SearXNGTransportError,
)


BASE_URL = "http://searxng.test"
SEARCH_URL = f"{BASE_URL}/search"


def provider_for(
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    base_url: str = BASE_URL,
    sleeper: Callable[[float], None] | None = None,
    max_attempts: int = 3,
) -> SearXNGSearchProvider:
    return SearXNGSearchProvider(
        base_url=base_url,
        transport=httpx.MockTransport(handler),
        sleeper=sleeper or (lambda _: None),
        max_attempts=max_attempts,
    )


def json_response(
    payload: object,
    *,
    status_code: int = 200,
    url: str = SEARCH_URL,
) -> httpx.Response:
    return httpx.Response(
        status_code,
        json=payload,
        request=httpx.Request("GET", url),
    )


def search_request(max_results: int = 10) -> SearchRequest:
    return SearchRequest(query="HVAC contractors Ohio", max_results=max_results)


def test_normal_searxng_json_response_normalizes_correctly() -> None:
    results = provider_for(
        lambda request: json_response(
            {
                "results": [
                    {
                        "title": "Ohio HVAC guide",
                        "url": "https://example.test/hvac",
                        "content": "Useful local HVAC research.",
                    }
                ]
            },
            url=str(request.url),
        )
    ).search(search_request())

    assert results == [
        SearchResult(
            title="Ohio HVAC guide",
            url="https://example.test/hvac",
            snippet="Useful local HVAC research.",
            rank=1,
            provider="searxng",
        )
    ]


def test_query_parameter_q_is_sent_correctly() -> None:
    seen_query: str | None = None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_query
        seen_query = request.url.params.get("q")
        return json_response({"results": []}, url=str(request.url))

    provider_for(handler).search(search_request())

    assert seen_query == "HVAC contractors Ohio"


def test_format_json_parameter_is_sent() -> None:
    seen_format: str | None = None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_format
        seen_format = request.url.params.get("format")
        return json_response({"results": []}, url=str(request.url))

    provider_for(handler).search(search_request())

    assert seen_format == "json"


def test_provider_is_exactly_searxng() -> None:
    results = provider_for(
        lambda request: json_response(
            {
                "results": [
                    {
                        "title": "Result",
                        "url": "https://example.test/result",
                    }
                ]
            },
            url=str(request.url),
        )
    ).search(search_request())

    assert results[0].provider == "searxng"


def test_ranks_begin_at_one() -> None:
    results = provider_for(
        lambda request: json_response(
            {
                "results": [
                    {"title": "A", "url": "https://example.test/a"},
                    {"title": "B", "url": "https://example.test/b"},
                ]
            },
            url=str(request.url),
        )
    ).search(search_request())

    assert [result.rank for result in results] == [1, 2]


def test_max_results_is_respected() -> None:
    results = provider_for(
        lambda request: json_response(
            {
                "results": [
                    {"title": "A", "url": "https://example.test/a"},
                    {"title": "B", "url": "https://example.test/b"},
                    {"title": "C", "url": "https://example.test/c"},
                ]
            },
            url=str(request.url),
        )
    ).search(search_request(max_results=2))

    assert [result.title for result in results] == ["A", "B"]


def test_snippets_map_from_content() -> None:
    results = provider_for(
        lambda request: json_response(
            {
                "results": [
                    {
                        "title": "Result",
                        "url": "https://example.test/result",
                        "content": "Mapped snippet.",
                    }
                ]
            },
            url=str(request.url),
        )
    ).search(search_request())

    assert results[0].snippet == "Mapped snippet."


def test_missing_optional_snippet_is_handled() -> None:
    results = provider_for(
        lambda request: json_response(
            {"results": [{"title": "Result", "url": "https://example.test/result"}]},
            url=str(request.url),
        )
    ).search(search_request())

    assert results[0].snippet is None


def test_zero_results_returns_empty_list() -> None:
    results = provider_for(
        lambda request: json_response({"results": []}, url=str(request.url))
    ).search(search_request())

    assert results == []


def test_malformed_individual_result_is_skipped() -> None:
    results = provider_for(
        lambda request: json_response(
            {
                "results": [
                    {"title": " ", "url": "https://example.test/bad"},
                    {"title": "Good", "url": "https://example.test/good"},
                ]
            },
            url=str(request.url),
        )
    ).search(search_request())

    assert [result.title for result in results] == ["Good"]


def test_non_http_url_result_is_skipped() -> None:
    results = provider_for(
        lambda request: json_response(
            {
                "results": [
                    {"title": "FTP", "url": "ftp://example.test/file"},
                    {"title": "HTTPS", "url": "https://example.test/page"},
                ]
            },
            url=str(request.url),
        )
    ).search(search_request())

    assert [str(result.url) for result in results] == ["https://example.test/page"]


def test_malformed_url_is_skipped() -> None:
    results = provider_for(
        lambda request: json_response(
            {
                "results": [
                    {"title": "Broken", "url": "not a url"},
                    {"title": "Good", "url": "https://example.test/good"},
                ]
            },
            url=str(request.url),
        )
    ).search(search_request())

    assert [result.title for result in results] == ["Good"]


def test_valid_entries_after_invalid_entries_receive_contiguous_ranks() -> None:
    results = provider_for(
        lambda request: json_response(
            {
                "results": [
                    {"title": "Broken", "url": "not a url"},
                    {"title": "A", "url": "https://example.test/a"},
                    {"title": " ", "url": "https://example.test/blank"},
                    {"title": "B", "url": "https://example.test/b"},
                ]
            },
            url=str(request.url),
        )
    ).search(search_request())

    assert [(result.title, result.rank) for result in results] == [("A", 1), ("B", 2)]


def test_duplicate_urls_are_deduplicated() -> None:
    results = provider_for(
        lambda request: json_response(
            {
                "results": [
                    {"title": "First", "url": "https://example.test/page"},
                    {"title": "Duplicate", "url": "https://example.test/page"},
                    {"title": "Second", "url": "https://example.test/other"},
                ]
            },
            url=str(request.url),
        )
    ).search(search_request())

    assert [result.title for result in results] == ["First", "Second"]
    assert [result.rank for result in results] == [1, 2]


def test_first_duplicate_occurrence_is_preserved() -> None:
    results = provider_for(
        lambda request: json_response(
            {
                "results": [
                    {
                        "title": "First",
                        "url": "https://example.test/page",
                        "content": "first snippet",
                    },
                    {
                        "title": "Duplicate",
                        "url": "https://example.test/page",
                        "content": "duplicate snippet",
                    },
                ]
            },
            url=str(request.url),
        )
    ).search(search_request())

    assert len(results) == 1
    assert results[0].title == "First"
    assert results[0].snippet == "first snippet"


def test_invalid_json_raises_typed_provider_error() -> None:
    with pytest.raises(SearXNGResponseError):
        provider_for(
            lambda request: httpx.Response(
                200,
                content=b"{not valid json",
                request=httpx.Request("GET", str(request.url)),
            )
        ).search(search_request())


def test_json_root_with_wrong_type_raises_error() -> None:
    with pytest.raises(SearXNGResponseError):
        provider_for(
            lambda request: json_response([], url=str(request.url))
        ).search(search_request())


def test_missing_results_structure_raises_error() -> None:
    with pytest.raises(SearXNGResponseError):
        provider_for(
            lambda request: json_response({"answers": ["not results"]}, url=str(request.url))
        ).search(search_request())


def test_results_with_wrong_type_raises_error() -> None:
    with pytest.raises(SearXNGResponseError):
        provider_for(
            lambda request: json_response({"results": {}}, url=str(request.url))
        ).search(search_request())


def test_completely_malformed_provider_payload_does_not_silently_become_empty() -> None:
    with pytest.raises(SearXNGResponseError):
        provider_for(
            lambda request: json_response("malformed", url=str(request.url))
        ).search(search_request())


def test_successful_200_response_works() -> None:
    results = provider_for(
        lambda request: json_response(
            {"results": [{"title": "OK", "url": "https://example.test/ok"}]},
            url=str(request.url),
        )
    ).search(search_request())

    assert results[0].title == "OK"


@pytest.mark.parametrize("status_code", [404, 403])
def test_permanent_http_error_fails_without_retry(status_code: int) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return json_response({"error": "nope"}, status_code=status_code, url=str(request.url))

    with pytest.raises(SearXNGHttpStatusError):
        provider_for(handler).search(search_request())

    assert calls == 1


@pytest.mark.parametrize("status_code", [429, 500, 503])
def test_transient_http_status_retries(status_code: int) -> None:
    calls = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return json_response({}, status_code=status_code, url=str(request.url))

    with pytest.raises(SearXNGHttpStatusError) as exc_info:
        provider_for(handler, sleeper=sleeps.append).search(search_request())

    assert exc_info.value.status_code == status_code
    assert calls == 3
    assert sleeps == [0.25, 0.5]


def test_transient_failure_followed_by_success_works() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return json_response({}, status_code=500, url=str(request.url))
        return json_response(
            {"results": [{"title": "Recovered", "url": "https://example.test/ok"}]},
            url=str(request.url),
        )

    results = provider_for(handler).search(search_request())

    assert [result.title for result in results] == ["Recovered"]
    assert calls == 2


def test_exhausted_transient_retries_fail() -> None:
    with pytest.raises(SearXNGHttpStatusError) as exc_info:
        provider_for(
            lambda request: json_response({}, status_code=502, url=str(request.url))
        ).search(search_request())

    assert exc_info.value.status_code == 502


def test_timeout_maps_to_typed_acquisition_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("synthetic timeout", request=request)

    with pytest.raises(SearXNGTimeoutError):
        provider_for(handler).search(search_request())


def test_transport_failure_maps_to_typed_acquisition_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("synthetic transport failure", request=request)

    with pytest.raises(SearXNGTransportError):
        provider_for(handler).search(search_request())


def test_responses_close_before_retry() -> None:
    first_stream = RecordingByteStream([b'{"error":"unavailable"}'])
    calls = 0

    def sleeper(_: float) -> None:
        assert first_stream.closed is True

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return streaming_response(first_stream, status_code=503, url=str(request.url))
        return json_response({"results": []}, url=str(request.url))

    provider_for(handler, sleeper=sleeper).search(search_request())

    assert first_stream.closed is True


def test_tests_do_not_actually_sleep_during_retries() -> None:
    sleeps: list[float] = []

    with pytest.raises(SearXNGHttpStatusError):
        provider_for(
            lambda request: json_response({}, status_code=500, url=str(request.url)),
            sleeper=sleeps.append,
        ).search(search_request())

    assert sleeps == [0.25, 0.5]


def test_injected_http_resource_is_closed_after_search() -> None:
    transport = RecordingTransport(lambda request: json_response({"results": []}, url=str(request.url)))
    provider = SearXNGSearchProvider(
        base_url=BASE_URL,
        transport=transport,
        sleeper=lambda _: None,
    )

    provider.search(search_request())

    assert transport.closed is True


def test_searxng_url_can_come_from_application_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_host: str | None = None
    monkeypatch.setenv("OUTREACH_SEARXNG_URL", "http://configured-searxng.test:9999")

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_host
        seen_host = request.url.host
        return json_response({"results": []}, url=str(request.url))

    SearXNGSearchProvider.from_settings(
        transport=httpx.MockTransport(handler),
        sleeper=lambda _: None,
    ).search(search_request())

    assert seen_host == "configured-searxng.test"


def test_configured_base_url_is_respected() -> None:
    seen_url: str | None = None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_url
        seen_url = str(request.url).split("?", 1)[0]
        return json_response({"results": []}, url=str(request.url))

    provider_for(handler, base_url="http://custom-searxng.test:7777").search(search_request())

    assert seen_url == "http://custom-searxng.test:7777/search"


@pytest.mark.parametrize("base_url", [" ", "not a url", "ftp://searxng.test"])
def test_invalid_base_url_fails_explicitly(base_url: str) -> None:
    with pytest.raises(InvalidSearXNGBaseUrlError):
        SearXNGSearchProvider(base_url=base_url, transport=httpx.MockTransport(lambda _: json_response({})))


def test_trailing_slash_handling_is_safe() -> None:
    seen_url: str | None = None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_url
        seen_url = str(request.url).split("?", 1)[0]
        return json_response({"results": []}, url=str(request.url))

    provider_for(handler, base_url=f"{BASE_URL}/").search(search_request())

    assert seen_url == SEARCH_URL


def test_returned_values_are_search_result_objects() -> None:
    results = provider_for(
        lambda request: json_response(
            {"results": [{"title": "Typed", "url": "https://example.test/typed"}]},
            url=str(request.url),
        )
    ).search(search_request())

    assert isinstance(results[0], SearchResult)


def test_no_public_network_calls_occur() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return json_response({"results": []}, url=str(request.url))

    provider_for(handler).search(search_request())

    assert calls == 1


def test_application_settings_include_default_searxng_url() -> None:
    assert load_config({}).searxng_url == "http://127.0.0.1:8888"


def test_environment_overrides_default_searxng_url() -> None:
    assert (
        load_config({"OUTREACH_SEARXNG_URL": "http://searxng.local:8888"}).searxng_url
        == "http://searxng.local:8888"
    )


def test_response_body_is_not_exposed_in_http_error_message() -> None:
    body = "REMOTE BODY MUST NOT APPEAR"

    with pytest.raises(SearXNGHttpStatusError) as exc_info:
        provider_for(
            lambda request: httpx.Response(
                500,
                content=body.encode("utf-8"),
                request=httpx.Request("GET", str(request.url)),
            ),
            max_attempts=1,
        ).search(search_request())

    assert body not in str(exc_info.value)


def test_answers_suggestions_and_infoboxes_are_not_results() -> None:
    results = provider_for(
        lambda request: json_response(
            {
                "answers": ["synthetic answer"],
                "suggestions": ["synthetic suggestion"],
                "infoboxes": [{"content": "synthetic infobox"}],
                "results": [],
            },
            url=str(request.url),
        )
    ).search(search_request())

    assert results == []


class RecordingTransport(httpx.BaseTransport):
    def __init__(self, handler: Callable[[httpx.Request], httpx.Response]) -> None:
        self._handler = handler
        self.closed = False

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return self._handler(request)

    def close(self) -> None:
        self.closed = True


class RecordingByteStream(httpx.SyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.closed = False

    def __iter__(self):
        yield from self._chunks

    def close(self) -> None:
        self.closed = True


def streaming_response(
    stream: httpx.SyncByteStream,
    *,
    status_code: int = 200,
    url: str = SEARCH_URL,
) -> httpx.Response:
    return httpx.Response(
        status_code,
        headers={"content-type": "application/json"},
        stream=stream,
        request=httpx.Request("GET", url),
    )
