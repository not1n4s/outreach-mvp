"""Provider-neutral research acquisition contracts and fetchers."""

from outreach_mvp.research.contract import (
    PageFetcher,
    RetrievedPage,
    SearchProvider,
    SearchRequest,
    SearchResult,
)
from outreach_mvp.research.fetcher import (
    HttpPageFetcher,
    InvalidResearchUrlError,
    ResearchAcquisitionError,
    ResearchHttpStatusError,
    ResearchTimeoutError,
    ResearchTransportError,
    ResponseTooLargeError,
    UnsupportedContentTypeError,
)

__all__ = [
    "HttpPageFetcher",
    "InvalidResearchUrlError",
    "PageFetcher",
    "ResearchAcquisitionError",
    "ResearchHttpStatusError",
    "ResearchTimeoutError",
    "ResearchTransportError",
    "ResponseTooLargeError",
    "RetrievedPage",
    "SearchProvider",
    "SearchRequest",
    "SearchResult",
    "UnsupportedContentTypeError",
]
