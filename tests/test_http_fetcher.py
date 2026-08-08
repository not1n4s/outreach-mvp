from __future__ import annotations

import logging
from typing import Callable

import httpx
import pytest

from outreach_mvp.research.contract import RetrievedPage
from outreach_mvp.research.fetcher import (
    HttpPageFetcher,
    InvalidResearchUrlError,
    ResearchHttpStatusError,
    ResearchTimeoutError,
    ResearchTransportError,
    ResponseTooLargeError,
    UnsupportedContentTypeError,
)


def response(
    status_code: int = 200,
    *,
    body: bytes | str = b"<html>synthetic</html>",
    content_type: str = "text/html",
    headers: dict[str, str] | None = None,
    url: str = "https://example.test/page",
) -> httpx.Response:
    content = body.encode("utf-8") if isinstance(body, str) else body
    response_headers = {"content-type": content_type}
    if headers:
        response_headers.update(headers)
    return httpx.Response(
        status_code,
        headers=response_headers,
        content=content,
        request=httpx.Request("GET", url),
    )


def fetcher_for(
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    sleeper: Callable[[float], None] | None = None,
    max_response_bytes: int = 2 * 1024 * 1024,
    max_attempts: int = 3,
) -> HttpPageFetcher:
    return HttpPageFetcher(
        transport=httpx.MockTransport(handler),
        sleeper=sleeper or (lambda _: None),
        max_response_bytes=max_response_bytes,
        max_attempts=max_attempts,
    )


def test_successful_html_fetch_returns_retrieved_page() -> None:
    page = fetcher_for(lambda request: response(url=str(request.url))).fetch(
        "https://example.test/page"
    )

    assert isinstance(page, RetrievedPage)
    assert page.body == "<html>synthetic</html>"


def test_another_successful_2xx_fetch_returns_retrieved_page() -> None:
    page = fetcher_for(
        lambda request: response(
            201,
            body="created",
            content_type="text/plain",
            url=str(request.url),
        )
    ).fetch("https://example.test/created")

    assert page.status_code == 201
    assert page.body == "created"


def test_successful_text_plain_fetch_works() -> None:
    page = fetcher_for(
        lambda request: response(
            body="plain text",
            content_type="text/plain",
            url=str(request.url),
        )
    ).fetch("https://example.test/page.txt")

    assert page.body == "plain text"
    assert page.content_type == "text/plain"


def test_application_xhtml_xml_fetch_works() -> None:
    page = fetcher_for(
        lambda request: response(
            body="<html />",
            content_type="application/xhtml+xml",
            url=str(request.url),
        )
    ).fetch("https://example.test/page.xhtml")

    assert page.content_type == "application/xhtml+xml"


def test_redirect_produces_correct_final_url() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://example.test/start":
            return httpx.Response(
                302,
                headers={"location": "https://example.test/final"},
                request=request,
            )
        return response(url=str(request.url))

    page = fetcher_for(handler).fetch("https://example.test/start")

    assert str(page.final_url) == "https://example.test/final"


def test_content_type_charset_parameter_is_accepted() -> None:
    page = fetcher_for(
        lambda request: response(
            body="hello",
            content_type="text/html; charset=utf-8",
            url=str(request.url),
        )
    ).fetch("https://example.test/page")

    assert page.content_type == "text/html; charset=utf-8"


def test_byte_count_matches_retrieved_content() -> None:
    page = fetcher_for(
        lambda request: response(
            body="hello",
            content_type="text/plain",
            url=str(request.url),
        )
    ).fetch("https://example.test/page")

    assert page.byte_count == 5


def test_byte_count_uses_bytes_for_multibyte_utf8_text() -> None:
    body = "café"

    page = fetcher_for(
        lambda request: response(
            body=body.encode("utf-8"),
            content_type="text/plain; charset=utf-8",
            url=str(request.url),
        )
    ).fetch("https://example.test/page")

    assert page.body == body
    assert len(page.body) == 4
    assert page.byte_count == 5


def test_size_limit_is_based_on_bytes_not_decoded_characters() -> None:
    with pytest.raises(ResponseTooLargeError):
        fetcher_for(
            lambda request: response(
                body="café".encode("utf-8"),
                content_type="text/plain; charset=utf-8",
                url=str(request.url),
            ),
            max_response_bytes=4,
        ).fetch("https://example.test/page")


def test_charset_parameter_is_honored_for_non_utf8_text() -> None:
    page = fetcher_for(
        lambda request: response(
            body="café".encode("iso-8859-1"),
            content_type="text/plain; charset=iso-8859-1",
            url=str(request.url),
        )
    ).fetch("https://example.test/page")

    assert page.body == "café"
    assert page.byte_count == 4


def test_unknown_charset_maps_to_research_transport_error() -> None:
    with pytest.raises(ResearchTransportError):
        fetcher_for(
            lambda request: response(
                body=b"hello",
                content_type="text/plain; charset=made-up-charset",
                url=str(request.url),
            )
        ).fetch("https://example.test/page")


@pytest.mark.parametrize(
    ("url", "error_type"),
    [
        (" ", InvalidResearchUrlError),
        ("not a url", InvalidResearchUrlError),
        ("ftp://example.test/page", InvalidResearchUrlError),
        ("file:///tmp/page.html", InvalidResearchUrlError),
    ],
)
def test_url_validation_failures(url: str, error_type: type[Exception]) -> None:
    with pytest.raises(error_type):
        fetcher_for(lambda request: response()).fetch(url)


@pytest.mark.parametrize("status_code", [404, 403])
def test_permanent_client_error_fails_without_retry(status_code: int) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return response(status_code, url=str(request.url))

    with pytest.raises(ResearchHttpStatusError):
        fetcher_for(handler).fetch("https://example.test/missing")

    assert calls == 1


def test_unresolved_final_redirect_status_fails_without_page() -> None:
    with pytest.raises(ResearchHttpStatusError) as exc_info:
        fetcher_for(lambda request: response(304, url=str(request.url))).fetch(
            "https://example.test/not-modified"
        )

    assert exc_info.value.status_code == 304


@pytest.mark.parametrize("status_code", [500, 503, 429])
def test_transient_http_status_retries(status_code: int) -> None:
    calls = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return response(status_code, url=str(request.url))

    with pytest.raises(ResearchHttpStatusError) as exc_info:
        fetcher_for(handler, sleeper=sleeps.append).fetch("https://example.test/flaky")

    assert exc_info.value.status_code == status_code
    assert calls == 3
    assert sleeps == [0.25, 0.5]


def test_transient_failure_followed_by_success_returns_page() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return response(500, url=str(request.url))
        return response(200, body="ok", content_type="text/plain", url=str(request.url))

    page = fetcher_for(handler).fetch("https://example.test/flaky")

    assert page.body == "ok"
    assert calls == 2


def test_exhausted_retry_attempts_raise_appropriate_error() -> None:
    with pytest.raises(ResearchHttpStatusError) as exc_info:
        fetcher_for(lambda request: response(502, url=str(request.url))).fetch(
            "https://example.test/flaky"
        )

    assert exc_info.value.status_code == 502


def test_timeout_maps_to_research_timeout_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("synthetic timeout", request=request)

    with pytest.raises(ResearchTimeoutError):
        fetcher_for(handler).fetch("https://example.test/timeout")


def test_transport_failure_maps_to_research_transport_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("synthetic transport failure", request=request)

    with pytest.raises(ResearchTransportError):
        fetcher_for(handler).fetch("https://example.test/failure")


def test_transient_transport_failure_is_retried() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("synthetic", request=request)
        return response(body="ok", content_type="text/plain", url=str(request.url))

    page = fetcher_for(handler).fetch("https://example.test/flaky")

    assert page.body == "ok"
    assert calls == 2


@pytest.mark.parametrize(
    "content_type",
    ["application/json", "image/png", "application/pdf"],
)
def test_unsupported_content_types_are_rejected(content_type: str) -> None:
    with pytest.raises(UnsupportedContentTypeError):
        fetcher_for(
            lambda request: response(
                content_type=content_type,
                url=str(request.url),
            )
        ).fetch("https://example.test/content")


def test_oversized_content_length_is_rejected() -> None:
    with pytest.raises(ResponseTooLargeError):
        fetcher_for(
            lambda request: response(
                headers={"content-length": "11"},
                body=b"",
                url=str(request.url),
            ),
            max_response_bytes=10,
        ).fetch("https://example.test/large")


def test_oversized_content_length_fails_before_body_consumption() -> None:
    stream = RecordingByteStream([b"01234567890"])

    def handler(request: httpx.Request) -> httpx.Response:
        return streaming_response(
            stream,
            headers={"content-length": "11"},
            url=str(request.url),
        )

    with pytest.raises(ResponseTooLargeError):
        fetcher_for(handler, max_response_bytes=10).fetch("https://example.test/large")

    assert stream.iterated is False
    assert stream.closed is True


def test_oversized_streamed_body_is_rejected_without_content_length() -> None:
    with pytest.raises(ResponseTooLargeError):
        fetcher_for(
            lambda request: response(
                body=b"01234567890",
                url=str(request.url),
            ),
            max_response_bytes=10,
        ).fetch("https://example.test/large")


def test_body_exactly_at_configured_limit_succeeds() -> None:
    page = fetcher_for(
        lambda request: response(
            body=b"0123456789",
            content_type="text/plain",
            url=str(request.url),
        ),
        max_response_bytes=10,
    ).fetch("https://example.test/exact")

    assert page.byte_count == 10
    assert page.body == "0123456789"


def test_body_one_byte_over_configured_limit_fails() -> None:
    with pytest.raises(ResponseTooLargeError):
        fetcher_for(
            lambda request: response(
                body=b"01234567890",
                content_type="text/plain",
                url=str(request.url),
            ),
            max_response_bytes=10,
        ).fetch("https://example.test/over")


def test_streaming_stops_after_size_limit_is_exceeded() -> None:
    stream = RecordingByteStream([b"12345", b"67890", b"extra"])

    with pytest.raises(ResponseTooLargeError):
        fetcher_for(
            lambda request: streaming_response(stream, url=str(request.url)),
            max_response_bytes=9,
        ).fetch("https://example.test/large")

    assert stream.iterated_chunks == 2
    assert stream.closed is True


def test_http_resources_are_closed() -> None:
    transport = RecordingTransport(lambda request: response(url=str(request.url)))
    fetcher = HttpPageFetcher(transport=transport, sleeper=lambda _: None)

    fetcher.fetch("https://example.test/page")

    assert transport.closed is True


def test_response_stream_is_closed_on_unsupported_content_type() -> None:
    stream = RecordingByteStream([b'{"not":"accepted"}'])

    with pytest.raises(UnsupportedContentTypeError):
        fetcher_for(
            lambda request: streaming_response(
                stream,
                content_type="application/json",
                url=str(request.url),
            )
        ).fetch("https://example.test/json")

    assert stream.closed is True


def test_response_stream_is_closed_on_http_error() -> None:
    stream = RecordingByteStream([b"not found"])

    with pytest.raises(ResearchHttpStatusError):
        fetcher_for(
            lambda request: streaming_response(
                stream,
                status_code=404,
                url=str(request.url),
            )
        ).fetch("https://example.test/missing")

    assert stream.closed is True


def test_retry_closes_previous_response_before_sleeping() -> None:
    first_stream = RecordingByteStream([b"unavailable"])
    calls = 0

    def sleeper(_: float) -> None:
        assert first_stream.closed is True

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return streaming_response(
                first_stream,
                status_code=503,
                url=str(request.url),
            )
        return response(body="ok", content_type="text/plain", url=str(request.url))

    page = fetcher_for(handler, sleeper=sleeper).fetch("https://example.test/flaky")

    assert page.body == "ok"
    assert first_stream.closed is True


def test_exception_messages_do_not_include_response_bodies() -> None:
    body = "RAW BODY MUST NOT APPEAR"

    with pytest.raises(ResearchHttpStatusError) as exc_info:
        fetcher_for(
            lambda request: response(500, body=body, url=str(request.url)),
            max_attempts=1,
        ).fetch("https://example.test/error")

    assert body not in str(exc_info.value)


def test_body_is_not_emitted_into_normal_logs(caplog: pytest.LogCaptureFixture) -> None:
    secret_body = "THIS BODY SHOULD NOT BE LOGGED"
    caplog.set_level(logging.INFO, logger="outreach_mvp.research.fetcher")

    fetcher_for(
        lambda request: response(
            body=secret_body,
            content_type="text/plain",
            url=str(request.url),
        )
    ).fetch("https://example.test/page")

    assert secret_body not in caplog.text


def test_tests_do_not_actually_sleep_during_retries() -> None:
    sleeps: list[float] = []

    with pytest.raises(ResearchHttpStatusError):
        fetcher_for(
            lambda request: response(500, url=str(request.url)),
            sleeper=sleeps.append,
        ).fetch("https://example.test/flaky")

    assert sleeps == [0.25, 0.5]


def test_no_external_network_access_occurs() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return response(url=str(request.url))

    fetcher_for(handler).fetch("https://example.test/page")

    assert calls == 1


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
        self.iterated = False
        self.iterated_chunks = 0

    def __iter__(self):
        self.iterated = True
        for chunk in self._chunks:
            self.iterated_chunks += 1
            yield chunk

    def close(self) -> None:
        self.closed = True


def streaming_response(
    stream: httpx.SyncByteStream,
    *,
    status_code: int = 200,
    content_type: str = "text/html",
    headers: dict[str, str] | None = None,
    url: str = "https://example.test/page",
) -> httpx.Response:
    response_headers = {"content-type": content_type}
    if headers:
        response_headers.update(headers)
    return httpx.Response(
        status_code,
        headers=response_headers,
        stream=stream,
        request=httpx.Request("GET", url),
    )
