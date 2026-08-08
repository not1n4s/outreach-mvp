"""Ordinary HTTP page retrieval for research acquisition."""

from __future__ import annotations

import codecs
from collections.abc import Callable
from datetime import datetime, timezone
import logging
import time

import httpx
from pydantic import ValidationError

from outreach_mvp.research.contract import (
    RetrievedPage,
    SUPPORTED_TEXT_CONTENT_TYPES,
    normalize_content_type,
)


LOGGER = logging.getLogger("outreach_mvp.research.fetcher")
DEFAULT_USER_AGENT = "OUTREACH-MVP-ResearchFetcher/0.1 (+local internal research)"
DEFAULT_TIMEOUT_SECONDS = 15.0
DEFAULT_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_SECONDS = 0.25
TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}


class ResearchAcquisitionError(Exception):
    """Base error for research acquisition failures."""


class InvalidResearchUrlError(ResearchAcquisitionError):
    def __init__(self, url: str, message: str = "Invalid research URL") -> None:
        self.url = url
        super().__init__(f"{message}: {url}")


class ResearchTimeoutError(ResearchAcquisitionError):
    def __init__(self, url: str) -> None:
        self.url = url
        super().__init__(f"Timed out while retrieving URL: {url}")


class ResearchTransportError(ResearchAcquisitionError):
    def __init__(self, url: str, message: str = "Transport failure") -> None:
        self.url = url
        super().__init__(f"{message} while retrieving URL: {url}")


class ResearchHttpStatusError(ResearchAcquisitionError):
    def __init__(self, url: str, status_code: int) -> None:
        self.url = url
        self.status_code = status_code
        super().__init__(f"Unexpected HTTP status {status_code} for URL: {url}")


class UnsupportedContentTypeError(ResearchAcquisitionError):
    def __init__(self, url: str, content_type: str | None) -> None:
        self.url = url
        self.content_type = content_type
        display_type = content_type or "missing"
        super().__init__(f"Unsupported content type {display_type} for URL: {url}")


class ResponseTooLargeError(ResearchAcquisitionError):
    def __init__(self, url: str, max_response_bytes: int) -> None:
        self.url = url
        self.max_response_bytes = max_response_bytes
        super().__init__(
            f"Response exceeded {max_response_bytes} bytes while retrieving URL: {url}"
        )


class HttpPageFetcher:
    """Fetch raw textual pages over ordinary HTTP with bounded retries and size.

    Each fetch operation creates and closes its own ``httpx.Client``. The fetcher
    supports injecting an ``httpx`` transport for deterministic tests, but does
    not accept or own a caller-created client.
    """

    def __init__(
        self,
        *,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
        sleeper: Callable[[float], None] = time.sleep,
        user_agent: str = DEFAULT_USER_AGENT,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if max_response_bytes < 0:
            raise ValueError("max_response_bytes must be non-negative")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if backoff_seconds < 0:
            raise ValueError("backoff_seconds must be non-negative")
        if not user_agent.strip():
            raise ValueError("user_agent must not be empty")

        self._timeout_seconds = timeout_seconds
        self._max_response_bytes = max_response_bytes
        self._max_attempts = max_attempts
        self._backoff_seconds = backoff_seconds
        self._sleeper = sleeper
        self._user_agent = user_agent
        self._transport = transport

    def fetch(self, url: str) -> RetrievedPage:
        validated_url = _validate_http_url(url)
        last_error: ResearchAcquisitionError | None = None

        with self._client() as client:
            for attempt in range(1, self._max_attempts + 1):
                LOGGER.info("Fetching URL %s attempt %s", validated_url, attempt)
                try:
                    page = self._fetch_once(client, validated_url, attempt)
                except (ResearchTimeoutError, ResearchTransportError) as exc:
                    LOGGER.warning(
                        "Transient retrieval failure for %s attempt %s: %s",
                        validated_url,
                        attempt,
                        exc.__class__.__name__,
                    )
                    last_error = exc
                    if attempt < self._max_attempts:
                        self._sleep_before_retry(attempt)
                        continue
                    raise exc
                except ResearchHttpStatusError as exc:
                    LOGGER.warning(
                        "HTTP status failure for %s attempt %s status=%s",
                        validated_url,
                        attempt,
                        exc.status_code,
                    )
                    last_error = exc
                    if (
                        exc.status_code in TRANSIENT_STATUS_CODES
                        and attempt < self._max_attempts
                    ):
                        self._sleep_before_retry(attempt)
                        continue
                    raise exc
                except ResearchAcquisitionError:
                    LOGGER.warning(
                        "Non-retryable retrieval failure for %s attempt %s",
                        validated_url,
                        attempt,
                    )
                    raise
                else:
                    LOGGER.info(
                        "Fetched URL %s attempt %s status=%s bytes=%s",
                        validated_url,
                        attempt,
                        page.status_code,
                        page.byte_count,
                    )
                    return page

        if last_error is not None:
            raise last_error
        raise ResearchTransportError(validated_url)

    def _fetch_once(
        self,
        client: httpx.Client,
        url: str,
        attempt: int,
    ) -> RetrievedPage:
        try:
            with client.stream("GET", url) as response:
                status_code = response.status_code
                if not 200 <= status_code <= 299:
                    raise ResearchHttpStatusError(url, status_code)

                content_type = response.headers.get("content-type")
                if content_type is None:
                    raise UnsupportedContentTypeError(url, content_type)
                normalized_content_type = normalize_content_type(content_type)
                if normalized_content_type not in SUPPORTED_TEXT_CONTENT_TYPES:
                    raise UnsupportedContentTypeError(url, content_type)

                content_length = response.headers.get("content-length")
                if _content_length_exceeds_limit(
                    content_length,
                    self._max_response_bytes,
                ):
                    raise ResponseTooLargeError(url, self._max_response_bytes)

                body_bytes = _read_limited_body(
                    response,
                    url,
                    self._max_response_bytes,
                )
                body = _decode_body(body_bytes, response, url)

                return RetrievedPage(
                    requested_url=url,
                    final_url=str(response.url),
                    status_code=status_code,
                    content_type=content_type,
                    retrieved_at=datetime.now(timezone.utc),
                    body=body,
                    byte_count=len(body_bytes),
                )
        except httpx.TimeoutException as exc:
            raise ResearchTimeoutError(url) from exc
        except httpx.TransportError as exc:
            raise ResearchTransportError(url) from exc
        except ValidationError as exc:
            raise ResearchTransportError(url, "Retrieved page validation failure") from exc
        finally:
            LOGGER.debug("Completed fetch attempt %s for %s", attempt, url)

    def _client(self) -> httpx.Client:
        return httpx.Client(
            follow_redirects=True,
            headers={"User-Agent": self._user_agent},
            timeout=httpx.Timeout(self._timeout_seconds),
            transport=self._transport,
        )

    def _sleep_before_retry(self, attempt: int) -> None:
        self._sleeper(self._backoff_seconds * attempt)


def _validate_http_url(url: str) -> str:
    if not url or not url.strip():
        raise InvalidResearchUrlError(url, "Research URL must not be blank")
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL as exc:
        raise InvalidResearchUrlError(url, "Malformed research URL") from exc
    if parsed.scheme not in {"http", "https"}:
        raise InvalidResearchUrlError(url, "Research URL must use http or https")
    if not parsed.host:
        raise InvalidResearchUrlError(url, "Research URL must include a host")
    return str(parsed)


def _content_length_exceeds_limit(
    content_length: str | None,
    max_response_bytes: int,
) -> bool:
    if content_length is None:
        return False
    try:
        return int(content_length) > max_response_bytes
    except ValueError:
        return False


def _read_limited_body(
    response: httpx.Response,
    url: str,
    max_response_bytes: int,
) -> bytes:
    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_bytes():
        total += len(chunk)
        if total > max_response_bytes:
            raise ResponseTooLargeError(url, max_response_bytes)
        chunks.append(chunk)
    return b"".join(chunks)


def _decode_body(body_bytes: bytes, response: httpx.Response, url: str) -> str:
    try:
        encoding = _response_encoding(response)
        return body_bytes.decode(encoding, errors="replace")
    except LookupError as exc:
        raise ResearchTransportError(url, "Unsupported text encoding") from exc


def _response_encoding(response: httpx.Response) -> str:
    charset = _declared_charset(response.headers.get("content-type"))
    encoding = charset or response.encoding or "utf-8"
    codecs.lookup(encoding)
    return encoding


def _declared_charset(content_type: str | None) -> str | None:
    if content_type is None:
        return None
    for parameter in content_type.split(";")[1:]:
        key, separator, value = parameter.partition("=")
        if separator and key.strip().lower() == "charset":
            charset = value.strip().strip('"').strip("'")
            return charset or None
    return None
