"""SearXNG JSON API adapter for research search acquisition."""

from __future__ import annotations

from collections.abc import Callable
import json
import logging
import time
from typing import Any

import httpx
from pydantic import ValidationError

from outreach_mvp.config import load_config
from outreach_mvp.research.contract import SearchRequest, SearchResult
from outreach_mvp.research.fetcher import (
    ResearchAcquisitionError,
    ResearchHttpStatusError,
    ResearchTimeoutError,
    ResearchTransportError,
)


LOGGER = logging.getLogger("outreach_mvp.research.searxng")
DEFAULT_USER_AGENT = "OUTREACH-MVP-SearXNGSearchProvider/0.1 (+local internal research)"
DEFAULT_TIMEOUT_SECONDS = 15.0
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_SECONDS = 0.25
TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}
PROVIDER_NAME = "searxng"


class SearXNGSearchError(ResearchAcquisitionError):
    """Base error for SearXNG search acquisition failures."""


class InvalidSearXNGBaseUrlError(SearXNGSearchError):
    def __init__(self, base_url: str, message: str = "Invalid SearXNG base URL") -> None:
        self.base_url = base_url
        super().__init__(f"{message}: {base_url}")


class SearXNGTimeoutError(SearXNGSearchError, ResearchTimeoutError):
    def __init__(self, url: str) -> None:
        self.url = url
        Exception.__init__(self, f"Timed out while searching SearXNG URL: {url}")


class SearXNGTransportError(SearXNGSearchError, ResearchTransportError):
    def __init__(self, url: str, message: str = "SearXNG transport failure") -> None:
        self.url = url
        Exception.__init__(self, f"{message} while searching SearXNG URL: {url}")


class SearXNGHttpStatusError(SearXNGSearchError, ResearchHttpStatusError):
    def __init__(self, url: str, status_code: int) -> None:
        self.url = url
        self.status_code = status_code
        Exception.__init__(
            self,
            f"Unexpected SearXNG HTTP status {status_code} for URL: {url}",
        )


class SearXNGResponseError(SearXNGSearchError):
    def __init__(self, url: str, message: str = "Malformed SearXNG response") -> None:
        self.url = url
        super().__init__(f"{message} for URL: {url}")


class SearXNGSearchProvider:
    """SearchProvider adapter for a configurable SearXNG JSON API instance.

    Each search operation creates and closes its own ``httpx.Client``. The
    provider supports injecting an ``httpx`` transport for deterministic tests,
    but does not accept or own a caller-created client.
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
        sleeper: Callable[[float], None] = time.sleep,
        user_agent: str = DEFAULT_USER_AGENT,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if backoff_seconds < 0:
            raise ValueError("backoff_seconds must be non-negative")
        if not user_agent.strip():
            raise ValueError("user_agent must not be empty")

        configured_base_url = base_url or load_config().searxng_url
        self._base_url = _validate_base_url(configured_base_url)
        self._search_url = _search_url(self._base_url)
        self._timeout_seconds = timeout_seconds
        self._max_attempts = max_attempts
        self._backoff_seconds = backoff_seconds
        self._sleeper = sleeper
        self._user_agent = user_agent
        self._transport = transport

    @classmethod
    def from_settings(
        cls,
        *,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
        sleeper: Callable[[float], None] = time.sleep,
        user_agent: str = DEFAULT_USER_AGENT,
        transport: httpx.BaseTransport | None = None,
    ) -> SearXNGSearchProvider:
        return cls(
            base_url=load_config().searxng_url,
            timeout_seconds=timeout_seconds,
            max_attempts=max_attempts,
            backoff_seconds=backoff_seconds,
            sleeper=sleeper,
            user_agent=user_agent,
            transport=transport,
        )

    def search(self, request: SearchRequest) -> list[SearchResult]:
        last_error: SearXNGSearchError | None = None

        with self._client() as client:
            for attempt in range(1, self._max_attempts + 1):
                LOGGER.info("Searching SearXNG URL %s attempt %s", self._search_url, attempt)
                try:
                    results = self._search_once(client, request, attempt)
                except (SearXNGTimeoutError, SearXNGTransportError) as exc:
                    LOGGER.warning(
                        "Transient SearXNG failure for %s attempt %s: %s",
                        self._search_url,
                        attempt,
                        exc.__class__.__name__,
                    )
                    last_error = exc
                    if attempt < self._max_attempts:
                        self._sleep_before_retry(attempt)
                        continue
                    raise exc
                except SearXNGHttpStatusError as exc:
                    LOGGER.warning(
                        "SearXNG HTTP status failure for %s attempt %s status=%s",
                        self._search_url,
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
                else:
                    LOGGER.info(
                        "SearXNG search returned %s usable results for %s",
                        len(results),
                        self._search_url,
                    )
                    return results

        if last_error is not None:
            raise last_error
        raise SearXNGTransportError(str(self._search_url))

    def _search_once(
        self,
        client: httpx.Client,
        request: SearchRequest,
        attempt: int,
    ) -> list[SearchResult]:
        try:
            with client.stream(
                "GET",
                str(self._search_url),
                params={"q": request.query, "format": "json"},
            ) as response:
                if not 200 <= response.status_code <= 299:
                    raise SearXNGHttpStatusError(str(self._search_url), response.status_code)
                payload = _parse_json_payload(response.read(), str(self._search_url))
                return _normalize_payload(payload, request.max_results, str(self._search_url))
        except httpx.TimeoutException as exc:
            raise SearXNGTimeoutError(str(self._search_url)) from exc
        except httpx.TransportError as exc:
            raise SearXNGTransportError(str(self._search_url)) from exc
        finally:
            LOGGER.debug("Completed SearXNG search attempt %s for %s", attempt, self._search_url)

    def _client(self) -> httpx.Client:
        return httpx.Client(
            follow_redirects=True,
            headers={"User-Agent": self._user_agent},
            timeout=httpx.Timeout(self._timeout_seconds),
            transport=self._transport,
        )

    def _sleep_before_retry(self, attempt: int) -> None:
        self._sleeper(self._backoff_seconds * attempt)


def _validate_base_url(base_url: str) -> str:
    if not base_url or not base_url.strip():
        raise InvalidSearXNGBaseUrlError(base_url, "SearXNG base URL must not be blank")
    try:
        parsed = httpx.URL(base_url)
    except httpx.InvalidURL as exc:
        raise InvalidSearXNGBaseUrlError(base_url, "Malformed SearXNG base URL") from exc
    if parsed.scheme not in {"http", "https"}:
        raise InvalidSearXNGBaseUrlError(
            base_url,
            "SearXNG base URL must use http or https",
        )
    if not parsed.host:
        raise InvalidSearXNGBaseUrlError(
            base_url,
            "SearXNG base URL must include a host",
        )
    return str(parsed).rstrip("/")


def _search_url(base_url: str) -> str:
    return f"{base_url}/search"


def _parse_json_payload(content: bytes, url: str) -> Any:
    try:
        return json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SearXNGResponseError(url, "Invalid SearXNG JSON response") from exc


def _normalize_payload(
    payload: Any,
    max_results: int,
    url: str,
) -> list[SearchResult]:
    if not isinstance(payload, dict):
        raise SearXNGResponseError(url, "SearXNG response root must be an object")
    if "results" not in payload:
        raise SearXNGResponseError(url, "SearXNG response is missing results")

    raw_results = payload["results"]
    if not isinstance(raw_results, list):
        raise SearXNGResponseError(url, "SearXNG results must be a list")

    normalized_results: list[SearchResult] = []
    seen_urls: set[str] = set()
    for raw_result in raw_results:
        result = _normalize_result(raw_result, len(normalized_results) + 1)
        if result is None:
            continue
        normalized_url = str(result.url)
        if normalized_url in seen_urls:
            continue
        seen_urls.add(normalized_url)
        normalized_results.append(result)
        if len(normalized_results) >= max_results:
            break
    return normalized_results


def _normalize_result(raw_result: Any, rank: int) -> SearchResult | None:
    if not isinstance(raw_result, dict):
        return None
    try:
        return SearchResult(
            title=raw_result.get("title"),
            url=raw_result.get("url"),
            snippet=raw_result.get("content"),
            rank=rank,
            provider=PROVIDER_NAME,
        )
    except ValidationError:
        return None
