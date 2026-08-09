"""Provider-neutral research acquisition contracts and fetchers."""

from outreach_mvp.research.contract import (
    PageFetcher,
    RetrievedPage,
    SearchProvider,
    SearchRequest,
    SearchResult,
)
from outreach_mvp.research.extraction import (
    BasicContentExtractor,
    ContentExtractionError,
    ContentExtractor,
    EmptyExtractedContentError,
    ExtractedDocument,
    UnsupportedExtractionContentTypeError,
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
from outreach_mvp.research.passages import (
    BasicPassageSegmenter,
    InvalidPassageConfigurationError,
    PassageSegmentationError,
    PassageSegmenter,
    ResearchPassage,
)
from outreach_mvp.research.searxng import (
    InvalidSearXNGBaseUrlError,
    SearXNGHttpStatusError,
    SearXNGResponseError,
    SearXNGSearchError,
    SearXNGSearchProvider,
    SearXNGTimeoutError,
    SearXNGTransportError,
)

__all__ = [
    "HttpPageFetcher",
    "InvalidResearchUrlError",
    "BasicContentExtractor",
    "BasicPassageSegmenter",
    "ContentExtractionError",
    "ContentExtractor",
    "EmptyExtractedContentError",
    "ExtractedDocument",
    "PageFetcher",
    "PassageSegmentationError",
    "PassageSegmenter",
    "ResearchAcquisitionError",
    "ResearchHttpStatusError",
    "ResearchTimeoutError",
    "ResearchTransportError",
    "ResearchPassage",
    "ResponseTooLargeError",
    "RetrievedPage",
    "SearchProvider",
    "SearchRequest",
    "SearchResult",
    "SearXNGHttpStatusError",
    "SearXNGResponseError",
    "SearXNGSearchError",
    "SearXNGSearchProvider",
    "SearXNGTimeoutError",
    "SearXNGTransportError",
    "UnsupportedContentTypeError",
    "UnsupportedExtractionContentTypeError",
    "InvalidPassageConfigurationError",
    "InvalidSearXNGBaseUrlError",
]
