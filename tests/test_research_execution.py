from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
import builtins
import os
import sqlite3
import subprocess
import time
from typing import Any

import pytest
from pydantic import ValidationError

from outreach_mvp.intelligence.evidence_candidates import (
    EvidenceCandidate,
    EvidenceCandidateExtractionError,
)
from outreach_mvp.intelligence.fact_promotion import (
    FactEvidencePromoter,
    FactPromotionEligibilityError,
    FactPromotionIntegrityError,
)
from outreach_mvp.intelligence.research_execution import (
    DEFAULT_MAX_PAGES,
    DEFAULT_MAX_PASSAGES,
    DEFAULT_MAX_SEARCH_RESULTS,
    MAX_PAGES_UPPER_BOUND,
    MAX_PASSAGES_UPPER_BOUND,
    MAX_SEARCH_RESULTS_UPPER_BOUND,
    ResearchExecutionIntegrityError,
    ResearchExecutionIssue,
    ResearchExecutionIssueKind,
    ResearchExecutionLimits,
    ResearchExecutionSearchError,
    ResearchExecutionStage,
    ResearchQueryExecutionResult,
    ResearchQueryExecutor,
    SequentialResearchQueryExecutor,
)
from outreach_mvp.intelligence.research_plan import SearchQuery
from outreach_mvp.intelligence.verification import (
    CandidateVerificationResult,
    EvidenceVerificationError,
    VerificationVerdict,
)
from outreach_mvp.models.evidence import (
    EvidenceClassification,
    FactEvidenceRecord,
    SourceEvidence,
    InferenceEvidenceRecord,
)
from outreach_mvp.research.contract import (
    RetrievedPage,
    SearchRequest,
    SearchResult,
)
from outreach_mvp.research.extraction import (
    ContentExtractionError,
    EmptyExtractedContentError,
    ExtractedDocument,
)
from outreach_mvp.research.fetcher import ResearchTransportError
from outreach_mvp.research.passages import PassageSegmentationError, ResearchPassage


NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def planned_query(
    *,
    query_id: str = "search_query_test",
    query: str = "HVAC contractors Ohio marketing",
) -> SearchQuery:
    return SearchQuery(query_id=query_id, query=query)


def search_result(
    *,
    url: str = "https://example.com/result",
    title: str = "Example result",
    rank: int = 1,
) -> SearchResult:
    return SearchResult(
        title=title,
        url=url,
        snippet="Example snippet",
        rank=rank,
        provider="fake",
    )


def page(
    *,
    requested_url: str = "https://example.com/result",
    final_url: str = "https://example.com/final",
    body: str = "Supported source text for the claim.",
) -> RetrievedPage:
    return RetrievedPage(
        requested_url=requested_url,
        final_url=final_url,
        status_code=200,
        content_type="text/plain",
        retrieved_at=NOW,
        body=body,
        byte_count=len(body.encode("utf-8")),
    )


def document(
    *,
    source_url: str = "https://example.com/final",
    text: str = "Supported source text for the claim.",
) -> ExtractedDocument:
    return ExtractedDocument(
        source_url=source_url,
        title="Example title",
        text=text,
        extracted_at=NOW,
        source_content_type="text/plain",
        character_count=len(text),
    )


def passage(
    *,
    passage_id: str = "passage_test",
    source_url: str = "https://example.com/final",
    text: str = "Supported source text for the claim.",
    ordinal: int = 1,
) -> ResearchPassage:
    return ResearchPassage(
        passage_id=passage_id,
        source_url=source_url,
        source_title="Example title",
        text=text,
        ordinal=ordinal,
        start_char=0,
        end_char=len(text),
        source_content_type="text/plain",
        source_character_count=len(text),
    )


def candidate(
    *,
    candidate_id: str = "candidate_test",
    passage_id: str = "passage_test",
    claim: str = "The source supports the claim.",
    supporting_text: str = "Supported source text",
    confidence: float = 0.8,
) -> EvidenceCandidate:
    return EvidenceCandidate(
        candidate_id=candidate_id,
        passage_id=passage_id,
        claim=claim,
        supporting_text=supporting_text,
        confidence=confidence,
    )


def verification(
    *,
    candidate_id: str = "candidate_test",
    passage_id: str = "passage_test",
    verdict: VerificationVerdict = VerificationVerdict.SUPPORTED_FACT,
    confidence: float = 0.9,
) -> CandidateVerificationResult:
    return CandidateVerificationResult(
        candidate_id=candidate_id,
        passage_id=passage_id,
        verdict=verdict,
        rationale="Directly supported.",
        confidence=confidence,
    )


def fact(
    *,
    fact_id: str = "fact_test",
    claim: str = "The source supports the claim.",
    evidence_text: str = "Supported source text",
    confidence: float = 0.9,
) -> FactEvidenceRecord:
    return FactEvidenceRecord(
        id=fact_id,
        classification=EvidenceClassification.FACT,
        claim=claim,
        source=SourceEvidence(
            url="https://example.com/final",
            source_type="public_web_page",
            retrieved_at=NOW,
            evidence_text=evidence_text,
        ),
        based_on=[],
        rationale=None,
        confidence=confidence,
    )


class FakeSearchProvider:
    def __init__(
        self,
        results: list[SearchResult] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.results = results or []
        self.error = error
        self.requests: list[SearchRequest] = []

    def search(self, request: SearchRequest) -> list[SearchResult]:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return self.results


class FakePageFetcher:
    def __init__(self, results: dict[str, RetrievedPage | Exception]) -> None:
        self.results = results
        self.urls: list[str] = []

    def fetch(self, url: str) -> RetrievedPage:
        self.urls.append(url)
        result = self.results[url]
        if isinstance(result, Exception):
            raise result
        return result


class FakeContentExtractor:
    def __init__(self, results: dict[str, ExtractedDocument | Exception]) -> None:
        self.results = results
        self.pages: list[RetrievedPage] = []

    def extract(self, page: RetrievedPage) -> ExtractedDocument:
        self.pages.append(page)
        result = self.results[str(page.final_url)]
        if isinstance(result, Exception):
            raise result
        return result


class FakePassageSegmenter:
    def __init__(self, results: dict[str, list[ResearchPassage] | Exception]) -> None:
        self.results = results
        self.documents: list[ExtractedDocument] = []

    def segment(self, document: ExtractedDocument) -> list[ResearchPassage]:
        self.documents.append(document)
        result = self.results[str(document.source_url)]
        if isinstance(result, Exception):
            raise result
        return result


class FakeCandidateExtractor:
    def __init__(self, results: dict[str, list[EvidenceCandidate] | Exception]) -> None:
        self.results = results
        self.passages: list[ResearchPassage] = []

    def extract(self, passage: ResearchPassage) -> list[EvidenceCandidate]:
        self.passages.append(passage)
        result = self.results[passage.passage_id]
        if isinstance(result, Exception):
            raise result
        return result


class FakeCandidateVerifier:
    def __init__(
        self,
        results: dict[str, list[CandidateVerificationResult] | Exception],
    ) -> None:
        self.results = results
        self.calls: list[tuple[ResearchPassage, list[EvidenceCandidate]]] = []

    def verify(
        self,
        passage: ResearchPassage,
        candidates: Sequence[EvidenceCandidate],
    ) -> list[CandidateVerificationResult]:
        self.calls.append((passage, list(candidates)))
        result = self.results[passage.passage_id]
        if isinstance(result, Exception):
            raise result
        return result


class FakeFactPromoter:
    def __init__(
        self,
        results: dict[str, FactEvidenceRecord | Exception] | None = None,
    ) -> None:
        self.results = results or {}
        self.calls: list[
            tuple[
                RetrievedPage,
                ResearchPassage,
                EvidenceCandidate,
                CandidateVerificationResult,
            ]
        ] = []

    def promote(
        self,
        page: RetrievedPage,
        passage: ResearchPassage,
        candidate: EvidenceCandidate,
        verification: CandidateVerificationResult,
    ) -> FactEvidenceRecord:
        self.calls.append((page, passage, candidate, verification))
        result = self.results.get(candidate.candidate_id, fact())
        if isinstance(result, Exception):
            raise result
        return result


def executor_components(
    *,
    search_results: list[SearchResult] | None = None,
    fetch_results: dict[str, RetrievedPage | Exception] | None = None,
    extraction_results: dict[str, ExtractedDocument | Exception] | None = None,
    segmentation_results: dict[str, list[ResearchPassage] | Exception] | None = None,
    candidate_results: dict[str, list[EvidenceCandidate] | Exception] | None = None,
    verification_results: dict[str, list[CandidateVerificationResult] | Exception]
    | None = None,
    promotion_results: dict[str, FactEvidenceRecord | Exception] | None = None,
    search_error: Exception | None = None,
    limits: ResearchExecutionLimits | None = None,
) -> tuple[
    SequentialResearchQueryExecutor,
    FakeSearchProvider,
    FakePageFetcher,
    FakeContentExtractor,
    FakePassageSegmenter,
    FakeCandidateExtractor,
    FakeCandidateVerifier,
    FakeFactPromoter,
]:
    default_result = search_result()
    default_page = page()
    default_document = document()
    default_passage = passage()
    default_candidate = candidate()
    default_verification = verification()

    search_provider = FakeSearchProvider(
        search_results if search_results is not None else [default_result],
        error=search_error,
    )
    page_fetcher = FakePageFetcher(
        fetch_results
        if fetch_results is not None
        else {str(default_result.url): default_page}
    )
    content_extractor = FakeContentExtractor(
        extraction_results
        if extraction_results is not None
        else {str(default_page.final_url): default_document}
    )
    passage_segmenter = FakePassageSegmenter(
        segmentation_results
        if segmentation_results is not None
        else {str(default_document.source_url): [default_passage]}
    )
    candidate_extractor = FakeCandidateExtractor(
        candidate_results
        if candidate_results is not None
        else {default_passage.passage_id: [default_candidate]}
    )
    candidate_verifier = FakeCandidateVerifier(
        verification_results
        if verification_results is not None
        else {default_passage.passage_id: [default_verification]}
    )
    fact_promoter = FakeFactPromoter(promotion_results)
    executor = SequentialResearchQueryExecutor(
        search_provider=search_provider,
        page_fetcher=page_fetcher,
        content_extractor=content_extractor,
        passage_segmenter=passage_segmenter,
        candidate_extractor=candidate_extractor,
        candidate_verifier=candidate_verifier,
        fact_promoter=fact_promoter,
        limits=limits,
    )
    return (
        executor,
        search_provider,
        page_fetcher,
        content_extractor,
        passage_segmenter,
        candidate_extractor,
        candidate_verifier,
        fact_promoter,
    )


def execute_default(**kwargs: Any) -> ResearchQueryExecutionResult:
    executor, *_ = executor_components(**kwargs)
    return executor.execute(planned_query())


def test_valid_default_limits() -> None:
    limits = ResearchExecutionLimits()

    assert limits.max_search_results == DEFAULT_MAX_SEARCH_RESULTS
    assert limits.max_pages == DEFAULT_MAX_PAGES
    assert limits.max_passages == DEFAULT_MAX_PASSAGES


@pytest.mark.parametrize(
    "field",
    ["max_search_results", "max_pages", "max_passages"],
)
def test_zero_limits_rejected(field: str) -> None:
    with pytest.raises(ValidationError):
        ResearchExecutionLimits(**{field: 0})


def test_invalid_max_pages_max_search_results_relationship_rejected() -> None:
    with pytest.raises(ValidationError):
        ResearchExecutionLimits(max_search_results=1, max_pages=2)


def test_extra_limit_field_rejected() -> None:
    with pytest.raises(ValidationError):
        ResearchExecutionLimits(max_search_results=1, max_pages=1, max_passages=1, extra=1)


def test_limit_upper_bounds_are_enforced() -> None:
    with pytest.raises(ValidationError):
        ResearchExecutionLimits(
            max_search_results=MAX_SEARCH_RESULTS_UPPER_BOUND + 1,
            max_pages=1,
            max_passages=1,
        )
    with pytest.raises(ValidationError):
        ResearchExecutionLimits(
            max_search_results=MAX_SEARCH_RESULTS_UPPER_BOUND,
            max_pages=MAX_PAGES_UPPER_BOUND + 1,
            max_passages=1,
        )
    with pytest.raises(ValidationError):
        ResearchExecutionLimits(
            max_search_results=1,
            max_pages=1,
            max_passages=MAX_PASSAGES_UPPER_BOUND + 1,
        )


def test_valid_empty_result_contract() -> None:
    result = ResearchQueryExecutionResult(
        query_id="search_query_test",
        query="query",
        search_results_received=0,
        pages_attempted=0,
        pages_processed=0,
        passages_processed=0,
        candidates_extracted=0,
        candidates_verified=0,
        facts=[],
        issues=[],
    )

    assert result.facts == []


def test_negative_counter_rejected() -> None:
    with pytest.raises(ValidationError):
        ResearchQueryExecutionResult(
            query_id="search_query_test",
            query="query",
            search_results_received=-1,
            pages_attempted=0,
            pages_processed=0,
            passages_processed=0,
            candidates_extracted=0,
            candidates_verified=0,
        )


def test_canonical_fact_evidence_record_accepted() -> None:
    result = ResearchQueryExecutionResult(
        query_id="search_query_test",
        query="query",
        search_results_received=0,
        pages_attempted=1,
        pages_processed=1,
        passages_processed=0,
        candidates_extracted=1,
        candidates_verified=1,
        facts=[fact()],
    )

    assert result.facts[0].classification is EvidenceClassification.FACT


@pytest.mark.parametrize(
    "payload",
    [
        {"pages_attempted": 0, "pages_processed": 1},
        {"candidates_extracted": 0, "candidates_verified": 1},
        {"candidates_extracted": 1, "candidates_verified": 0, "facts": [fact()]},
    ],
)
def test_result_cross_field_integrity_rejected(payload: dict[str, object]) -> None:
    base = {
        "query_id": "search_query_test",
        "query": "query",
        "search_results_received": 0,
        "pages_attempted": 0,
        "pages_processed": 0,
        "passages_processed": 0,
        "candidates_extracted": 0,
        "candidates_verified": 0,
    }
    base.update(payload)

    with pytest.raises(ValidationError):
        ResearchQueryExecutionResult(**base)


def test_extra_result_field_rejected() -> None:
    with pytest.raises(ValidationError):
        ResearchQueryExecutionResult(
            query_id="search_query_test",
            query="query",
            search_results_received=0,
            pages_attempted=0,
            pages_processed=0,
            passages_processed=0,
            candidates_extracted=0,
            candidates_verified=0,
            unknown="nope",
        )


def test_valid_issue_accepted() -> None:
    issue = ResearchExecutionIssue(
        stage=ResearchExecutionStage.FETCH,
        kind=ResearchExecutionIssueKind.FETCH_FAILED,
        source_url="https://example.com/result",
    )

    assert issue.source_url is not None


@pytest.mark.parametrize(
    "payload",
    [
        {"stage": "BAD", "kind": ResearchExecutionIssueKind.FETCH_FAILED},
        {"stage": ResearchExecutionStage.FETCH, "kind": "BAD"},
    ],
)
def test_invalid_issue_stage_or_kind_rejected(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ResearchExecutionIssue(**payload)


def test_search_query_converted_to_search_request_correctly() -> None:
    executor, search_provider, *_ = executor_components()
    query = planned_query(query="dentists Florida marketing")

    executor.execute(query)

    assert search_provider.requests == [
        SearchRequest(query="dentists Florida marketing", max_results=3)
    ]


def test_max_search_results_requested() -> None:
    executor, search_provider, *_ = executor_components(
        limits=ResearchExecutionLimits(max_search_results=5, max_pages=2, max_passages=1)
    )

    executor.execute(planned_query())

    assert search_provider.requests[0].max_results == 5


def test_provider_result_order_preserved() -> None:
    first = search_result(url="https://example.com/one", rank=1)
    second = search_result(url="https://example.com/two", rank=2)
    first_page = page(
        requested_url=str(first.url),
        final_url="https://example.com/one-final",
    )
    second_page = page(
        requested_url=str(second.url),
        final_url="https://example.com/two-final",
    )
    first_doc = document(source_url=str(first_page.final_url))
    second_doc = document(source_url=str(second_page.final_url))
    first_passage = passage(passage_id="passage_one", source_url=str(first_page.final_url))
    second_passage = passage(passage_id="passage_two", source_url=str(second_page.final_url))
    executor, _, page_fetcher, *_ = executor_components(
        search_results=[first, second],
        fetch_results={str(first.url): first_page, str(second.url): second_page},
        extraction_results={
            str(first_page.final_url): first_doc,
            str(second_page.final_url): second_doc,
        },
        segmentation_results={
            str(first_doc.source_url): [first_passage],
            str(second_doc.source_url): [second_passage],
        },
        candidate_results={"passage_one": [], "passage_two": []},
        limits=ResearchExecutionLimits(max_search_results=2, max_pages=2, max_passages=2),
    )

    executor.execute(planned_query())

    assert page_fetcher.urls == [str(first.url), str(second.url)]


def test_provider_over_return_is_bounded() -> None:
    results = [
        search_result(url=f"https://example.com/{index}", rank=index)
        for index in range(1, 5)
    ]
    fetch_results = {
        str(result.url): page(
            requested_url=str(result.url),
            final_url=f"https://example.com/final-{index}",
        )
        for index, result in enumerate(results, start=1)
    }
    extraction_results = {
        str(item.final_url): document(source_url=str(item.final_url))
        for item in fetch_results.values()
        if isinstance(item, RetrievedPage)
    }
    segmentation_results = {
        final_url: [passage(passage_id=f"passage_{index}", source_url=final_url)]
        for index, final_url in enumerate(extraction_results, start=1)
    }
    candidate_results = {f"passage_{index}": [] for index in range(1, 5)}
    executor, _, page_fetcher, *_ = executor_components(
        search_results=results,
        fetch_results=fetch_results,
        extraction_results=extraction_results,
        segmentation_results=segmentation_results,
        candidate_results=candidate_results,
        limits=ResearchExecutionLimits(max_search_results=2, max_pages=2, max_passages=2),
    )

    result = executor.execute(planned_query())

    assert result.search_results_received == 2
    assert page_fetcher.urls == [str(results[0].url), str(results[1].url)]


def test_zero_search_results_returns_clean_zero_result() -> None:
    result = execute_default(search_results=[])

    assert result.pages_attempted == 0
    assert result.passages_processed == 0
    assert result.facts == []
    assert result.issues == []


def test_search_query_not_mutated() -> None:
    executor, *_ = executor_components()
    query = planned_query()
    before = query.model_dump(mode="json")

    executor.execute(query)

    assert query.model_dump(mode="json") == before


def test_successful_pipeline_calls_each_component_and_returns_fact() -> None:
    (
        executor,
        _search_provider,
        page_fetcher,
        content_extractor,
        passage_segmenter,
        candidate_extractor,
        candidate_verifier,
        fact_promoter,
    ) = executor_components()

    result = executor.execute(planned_query())

    assert page_fetcher.urls == ["https://example.com/result"]
    assert len(content_extractor.pages) == 1
    assert len(passage_segmenter.documents) == 1
    assert len(candidate_extractor.passages) == 1
    assert len(candidate_verifier.calls) == 1
    assert len(fact_promoter.calls) == 1
    assert result.facts == [fact()]


def test_exact_original_objects_passed_to_promoter() -> None:
    source_result = search_result()
    source_page = page()
    source_document = document()
    source_passage = passage()
    source_candidate = candidate()
    source_verification = verification()
    executor, _, _, _, _, _, _, fact_promoter = executor_components(
        search_results=[source_result],
        fetch_results={str(source_result.url): source_page},
        extraction_results={str(source_page.final_url): source_document},
        segmentation_results={str(source_document.source_url): [source_passage]},
        candidate_results={source_passage.passage_id: [source_candidate]},
        verification_results={source_passage.passage_id: [source_verification]},
    )

    executor.execute(planned_query())

    promoted_page, promoted_passage, promoted_candidate, promoted_verification = (
        fact_promoter.calls[0]
    )
    assert promoted_page is source_page
    assert promoted_passage is source_passage
    assert promoted_candidate is source_candidate
    assert promoted_verification is source_verification


def test_empty_candidates_skip_verifier_and_promoter() -> None:
    executor, _, _, _, _, _, verifier, promoter = executor_components(
        candidate_results={"passage_test": []}
    )

    result = executor.execute(planned_query())

    assert verifier.calls == []
    assert promoter.calls == []
    assert result.passages_processed == 1


@pytest.mark.parametrize(
    "verdict",
    [
        VerificationVerdict.INFERENCE_OR_OVERREACH,
        VerificationVerdict.REJECT,
    ],
)
def test_non_supported_verdicts_do_not_promote(verdict: VerificationVerdict) -> None:
    executor, _, _, _, _, _, _, promoter = executor_components(
        verification_results={"passage_test": [verification(verdict=verdict)]}
    )

    result = executor.execute(planned_query())

    assert promoter.calls == []
    assert result.facts == []
    assert all(not isinstance(item, InferenceEvidenceRecord) for item in result.facts)


def test_supported_fact_promotes() -> None:
    result = execute_default()

    assert result.facts == [fact()]


def test_verifier_output_order_maps_by_candidate_id_not_position() -> None:
    candidate_a = candidate(candidate_id="candidate_a", claim="Claim A")
    candidate_b = candidate(candidate_id="candidate_b", claim="Claim B")
    candidate_c = candidate(candidate_id="candidate_c", claim="Claim C")
    verification_c = verification(candidate_id="candidate_c")
    verification_a = verification(
        candidate_id="candidate_a",
        verdict=VerificationVerdict.INFERENCE_OR_OVERREACH,
    )
    verification_b = verification(candidate_id="candidate_b")
    executor, _, _, _, _, _, _, promoter = executor_components(
        candidate_results={"passage_test": [candidate_a, candidate_b, candidate_c]},
        verification_results={
            "passage_test": [verification_c, verification_a, verification_b]
        },
        promotion_results={
            "candidate_b": fact(fact_id="fact_b", claim="Claim B"),
            "candidate_c": fact(fact_id="fact_c", claim="Claim C"),
        },
    )

    result = executor.execute(planned_query())

    assert [call[2] for call in promoter.calls] == [candidate_c, candidate_b]
    assert [call[3] for call in promoter.calls] == [verification_c, verification_b]
    assert [item.id for item in result.facts] == ["fact_c", "fact_b"]


@pytest.mark.parametrize(
    "verification_payload",
    [
        [verification(candidate_id="candidate_unknown")],
        [verification(candidate_id="candidate_test"), verification(candidate_id="candidate_test")],
        [],
        [verification(candidate_id="candidate_test", passage_id="passage_other")],
    ],
)
def test_faulty_verifier_completeness_raises_integrity_error(
    verification_payload: list[CandidateVerificationResult],
) -> None:
    executor, *_ = executor_components(
        verification_results={"passage_test": verification_payload}
    )

    with pytest.raises(ResearchExecutionIntegrityError):
        executor.execute(planned_query())


@pytest.mark.parametrize(
    "candidate_payload",
    [
        [
            candidate(candidate_id="candidate_same"),
            candidate(candidate_id="candidate_same", claim="Other claim"),
        ],
        [candidate(passage_id="passage_other")],
    ],
)
def test_faulty_candidate_provenance_raises_integrity_error(
    candidate_payload: list[EvidenceCandidate],
) -> None:
    executor, *_ = executor_components(
        candidate_results={"passage_test": candidate_payload}
    )

    with pytest.raises(ResearchExecutionIntegrityError):
        executor.execute(planned_query())


def test_page_limit_respected() -> None:
    result = execute_two_pages(
        limits=ResearchExecutionLimits(max_search_results=2, max_pages=1, max_passages=2)
    )

    assert result.pages_attempted == 1
    assert result.pages_processed == 1


def test_global_passage_limit_respected() -> None:
    first_page = page()
    first_doc = document()
    passages = [
        passage(passage_id="passage_one"),
        passage(passage_id="passage_two", ordinal=2),
        passage(passage_id="passage_three", ordinal=3),
    ]
    result = execute_default(
        segmentation_results={str(first_doc.source_url): passages},
        candidate_results={
            "passage_one": [],
            "passage_two": [],
            "passage_three": [],
        },
        limits=ResearchExecutionLimits(max_search_results=1, max_pages=1, max_passages=2),
    )

    assert first_page.final_url
    assert result.passages_processed == 2


def test_passage_budget_across_pages_stops_at_global_limit() -> None:
    first = search_result(url="https://example.com/one", rank=1)
    second = search_result(url="https://example.com/two", rank=2)
    first_page = page(
        requested_url=str(first.url),
        final_url="https://example.com/one-final",
    )
    second_page = page(
        requested_url=str(second.url),
        final_url="https://example.com/two-final",
    )
    first_doc = document(source_url=str(first_page.final_url))
    second_doc = document(source_url=str(second_page.final_url))
    first_passage = passage(passage_id="passage_one", source_url=str(first_page.final_url))
    second_passages = [
        passage(passage_id="passage_two", source_url=str(second_page.final_url)),
        passage(passage_id="passage_three", source_url=str(second_page.final_url), ordinal=2),
        passage(passage_id="passage_four", source_url=str(second_page.final_url), ordinal=3),
    ]
    executor, _, _, _, _, candidate_extractor, *_ = executor_components(
        search_results=[first, second],
        fetch_results={str(first.url): first_page, str(second.url): second_page},
        extraction_results={
            str(first_page.final_url): first_doc,
            str(second_page.final_url): second_doc,
        },
        segmentation_results={
            str(first_doc.source_url): [first_passage],
            str(second_doc.source_url): second_passages,
        },
        candidate_results={
            "passage_one": [],
            "passage_two": [],
            "passage_three": [],
            "passage_four": [],
        },
        limits=ResearchExecutionLimits(max_search_results=2, max_pages=2, max_passages=2),
    )

    result = executor.execute(planned_query())

    assert result.passages_processed == 2
    assert [item.passage_id for item in candidate_extractor.passages] == [
        "passage_one",
        "passage_two",
    ]


def test_later_pages_not_fetched_after_passage_budget_exhausted() -> None:
    first = search_result(url="https://example.com/one", rank=1)
    second = search_result(url="https://example.com/two", rank=2)
    first_page = page(
        requested_url=str(first.url),
        final_url="https://example.com/one-final",
    )
    first_doc = document(source_url=str(first_page.final_url))
    passages = [
        passage(passage_id="passage_one", source_url=str(first_page.final_url)),
        passage(passage_id="passage_two", source_url=str(first_page.final_url), ordinal=2),
        passage(passage_id="passage_three", source_url=str(first_page.final_url), ordinal=3),
    ]
    executor, _, page_fetcher, *_ = executor_components(
        search_results=[first, second],
        fetch_results={str(first.url): first_page},
        extraction_results={str(first_page.final_url): first_doc},
        segmentation_results={str(first_doc.source_url): passages},
        candidate_results={
            "passage_one": [],
            "passage_two": [],
            "passage_three": [],
        },
        limits=ResearchExecutionLimits(max_search_results=2, max_pages=2, max_passages=2),
    )

    result = executor.execute(planned_query())

    assert result.passages_processed == 2
    assert page_fetcher.urls == [str(first.url)]


def test_passage_budget_spans_multiple_pages() -> None:
    first = search_result(url="https://example.com/one", rank=1)
    second = search_result(url="https://example.com/two", rank=2)
    first_page = page(
        requested_url=str(first.url),
        final_url="https://example.com/one-final",
    )
    second_page = page(
        requested_url=str(second.url),
        final_url="https://example.com/two-final",
    )
    first_doc = document(source_url=str(first_page.final_url))
    second_doc = document(source_url=str(second_page.final_url))
    second_passage = passage(passage_id="passage_two", source_url=str(second_page.final_url))
    result = execute_default(
        search_results=[first, second],
        fetch_results={str(first.url): first_page, str(second.url): second_page},
        extraction_results={
            str(first_page.final_url): first_doc,
            str(second_page.final_url): second_doc,
        },
        segmentation_results={
            str(first_doc.source_url): [],
            str(second_doc.source_url): [second_passage],
        },
        candidate_results={"passage_two": []},
        limits=ResearchExecutionLimits(max_search_results=2, max_pages=2, max_passages=1),
    )

    assert result.pages_processed == 2
    assert result.passages_processed == 1


def test_executor_stops_expensive_passage_processing_at_budget() -> None:
    executor, _, _, _, _, candidate_extractor, *_ = two_page_components(
        limits=ResearchExecutionLimits(max_search_results=2, max_pages=2, max_passages=1)
    )

    executor.execute(planned_query())

    assert [item.passage_id for item in candidate_extractor.passages] == ["passage_one"]


def test_duplicate_final_url_processed_once_and_attempted_twice() -> None:
    first = search_result(url="https://example.com/old", rank=1)
    second = search_result(url="https://example.com/home", rank=2)
    final_page_one = page(
        requested_url=str(first.url),
        final_url="https://example.com/home",
    )
    final_page_two = page(
        requested_url=str(second.url),
        final_url="https://example.com/home",
    )
    result = execute_default(
        search_results=[first, second],
        fetch_results={str(first.url): final_page_one, str(second.url): final_page_two},
        extraction_results={str(final_page_one.final_url): document(source_url=str(final_page_one.final_url))},
        segmentation_results={str(final_page_one.final_url): [passage(source_url=str(final_page_one.final_url))]},
        candidate_results={"passage_test": []},
        limits=ResearchExecutionLimits(max_search_results=2, max_pages=2, max_passages=2),
    )

    assert result.pages_attempted == 2
    assert result.pages_processed == 1


def test_redirect_duplicate_does_not_consume_unique_page_budget() -> None:
    first = search_result(url="https://example.com/old", rank=1)
    second = search_result(url="https://example.com/home", rank=2)
    third = search_result(url="https://example.com/other", rank=3)
    final_page_one = page(
        requested_url=str(first.url),
        final_url="https://example.com/home",
    )
    final_page_two = page(
        requested_url=str(second.url),
        final_url="https://example.com/home",
    )
    final_page_three = page(
        requested_url=str(third.url),
        final_url="https://example.com/other-final",
    )
    result = execute_default(
        search_results=[first, second, third],
        fetch_results={
            str(first.url): final_page_one,
            str(second.url): final_page_two,
            str(third.url): final_page_three,
        },
        extraction_results={
            str(final_page_one.final_url): document(source_url=str(final_page_one.final_url)),
            str(final_page_three.final_url): document(source_url=str(final_page_three.final_url)),
        },
        segmentation_results={
            str(final_page_one.final_url): [passage(source_url=str(final_page_one.final_url))],
            str(final_page_three.final_url): [
                passage(passage_id="passage_three", source_url=str(final_page_three.final_url))
            ],
        },
        candidate_results={"passage_test": [], "passage_three": []},
        limits=ResearchExecutionLimits(max_search_results=3, max_pages=2, max_passages=3),
    )

    assert result.pages_attempted == 3
    assert result.pages_processed == 2


def test_page_budget_allows_failures_before_two_successful_pages() -> None:
    first = search_result(url="https://example.com/fail", rank=1)
    second = search_result(url="https://example.com/one", rank=2)
    third = search_result(url="https://example.com/two", rank=3)
    second_page = page(
        requested_url=str(second.url),
        final_url="https://example.com/one-final",
    )
    third_page = page(
        requested_url=str(third.url),
        final_url="https://example.com/two-final",
    )
    result = execute_default(
        search_results=[first, second, third],
        fetch_results={
            str(first.url): ResearchTransportError(str(first.url)),
            str(second.url): second_page,
            str(third.url): third_page,
        },
        extraction_results={
            str(second_page.final_url): document(source_url=str(second_page.final_url)),
            str(third_page.final_url): document(source_url=str(third_page.final_url)),
        },
        segmentation_results={
            str(second_page.final_url): [passage(source_url=str(second_page.final_url))],
            str(third_page.final_url): [
                passage(passage_id="passage_three", source_url=str(third_page.final_url))
            ],
        },
        candidate_results={"passage_test": [], "passage_three": []},
        limits=ResearchExecutionLimits(max_search_results=3, max_pages=2, max_passages=3),
    )

    assert result.pages_attempted == 3
    assert result.pages_processed == 2


def test_distinct_final_urls_both_process_within_limits() -> None:
    result = execute_two_pages(
        limits=ResearchExecutionLimits(max_search_results=2, max_pages=2, max_passages=2)
    )

    assert result.pages_processed == 2


def test_duplicate_fact_id_deduplicated_and_first_order_preserved() -> None:
    result = execute_default(
        candidate_results={
            "passage_test": [
                candidate(candidate_id="candidate_one"),
                candidate(candidate_id="candidate_two", claim="Second claim"),
            ]
        },
        verification_results={
            "passage_test": [
                verification(candidate_id="candidate_one"),
                verification(candidate_id="candidate_two"),
            ]
        },
        promotion_results={
            "candidate_one": fact(fact_id="fact_same"),
            "candidate_two": fact(fact_id="fact_same"),
        },
    )

    assert [item.id for item in result.facts] == ["fact_same"]


def test_same_fact_id_different_payload_raises_integrity_error() -> None:
    executor, *_ = executor_components(
        candidate_results={
            "passage_test": [
                candidate(candidate_id="candidate_one"),
                candidate(candidate_id="candidate_two", claim="Second claim"),
            ]
        },
        verification_results={
            "passage_test": [
                verification(candidate_id="candidate_one"),
                verification(candidate_id="candidate_two"),
            ]
        },
        promotion_results={
            "candidate_one": fact(fact_id="fact_same", claim="First claim"),
            "candidate_two": fact(fact_id="fact_same", claim="Second claim"),
        },
    )

    with pytest.raises(ResearchExecutionIntegrityError):
        executor.execute(planned_query())


def test_counter_semantics_for_successful_result() -> None:
    result = execute_default()

    assert result.search_results_received == 1
    assert result.pages_attempted == 1
    assert result.pages_processed == 1
    assert result.passages_processed == 1
    assert result.candidates_extracted == 1
    assert result.candidates_verified == 1
    assert len(result.facts) == 1


def test_candidate_counter_semantics_for_verifier_failure() -> None:
    result = execute_default(
        candidate_results={
            "passage_test": [
                candidate(candidate_id="candidate_one"),
                candidate(candidate_id="candidate_two", claim="Second claim"),
            ]
        },
        verification_results={"passage_test": EvidenceVerificationError("verifier failed")},
    )

    assert result.candidates_extracted == 2
    assert result.candidates_verified == 0
    assert result.facts == []


def test_candidate_counter_semantics_for_extractor_failure() -> None:
    result = execute_default(
        candidate_results={"passage_test": EvidenceCandidateExtractionError("extractor failed")}
    )

    assert result.passages_processed == 1
    assert result.candidates_extracted == 0
    assert result.candidates_verified == 0


def test_reject_and_inference_verdicts_count_as_verified() -> None:
    result = execute_default(
        candidate_results={
            "passage_test": [
                candidate(candidate_id="candidate_inference"),
                candidate(candidate_id="candidate_reject", claim="Rejected claim"),
            ]
        },
        verification_results={
            "passage_test": [
                verification(
                    candidate_id="candidate_inference",
                    verdict=VerificationVerdict.INFERENCE_OR_OVERREACH,
                ),
                verification(
                    candidate_id="candidate_reject",
                    verdict=VerificationVerdict.REJECT,
                ),
            ]
        },
    )

    assert result.candidates_verified == 2
    assert result.facts == []
    assert result.issues == []


@pytest.mark.parametrize(
    ("stage", "kind", "kwargs"),
    [
        (
            ResearchExecutionStage.FETCH,
            ResearchExecutionIssueKind.FETCH_FAILED,
            {"fetch_results": {"https://example.com/result": ResearchTransportError("https://example.com/result")}},
        ),
        (
            ResearchExecutionStage.EXTRACTION,
            ResearchExecutionIssueKind.EXTRACTION_FAILED,
            {"extraction_results": {"https://example.com/final": EmptyExtractedContentError("empty")}},
        ),
        (
            ResearchExecutionStage.SEGMENTATION,
            ResearchExecutionIssueKind.SEGMENTATION_FAILED,
            {"segmentation_results": {"https://example.com/final": PassageSegmentationError("bad")}},
        ),
        (
            ResearchExecutionStage.CANDIDATE_EXTRACTION,
            ResearchExecutionIssueKind.CANDIDATE_EXTRACTION_FAILED,
            {"candidate_results": {"passage_test": EvidenceCandidateExtractionError("bad")}},
        ),
        (
            ResearchExecutionStage.VERIFICATION,
            ResearchExecutionIssueKind.VERIFICATION_FAILED,
            {"verification_results": {"passage_test": EvidenceVerificationError("bad")}},
        ),
    ],
)
def test_typed_recoverable_failures_record_sanitized_issue(
    stage: ResearchExecutionStage,
    kind: ResearchExecutionIssueKind,
    kwargs: dict[str, object],
) -> None:
    result = execute_default(**kwargs)

    assert result.issues == [
        ResearchExecutionIssue(
            stage=stage,
            kind=kind,
            source_url="https://example.com/result"
            if stage is ResearchExecutionStage.FETCH
            else "https://example.com/final",
            passage_id="passage_test"
            if stage
            in {
                ResearchExecutionStage.CANDIDATE_EXTRACTION,
                ResearchExecutionStage.VERIFICATION,
            }
            else None,
        )
    ]
    serialized = result.model_dump_json()
    assert "Supported source text for the claim." not in serialized
    assert "raw" not in serialized.casefold()


def test_ollama_style_verification_error_is_labeled_verification_stage() -> None:
    result = execute_default(
        verification_results={
            "passage_test": EvidenceCandidateExtractionError("ollama verifier failed")
        }
    )

    assert result.issues == [
        ResearchExecutionIssue(
            stage=ResearchExecutionStage.VERIFICATION,
            kind=ResearchExecutionIssueKind.VERIFICATION_FAILED,
            source_url="https://example.com/final",
            passage_id="passage_test",
        )
    ]


def test_later_page_can_produce_fact_after_recoverable_failure() -> None:
    first = search_result(url="https://example.com/bad", rank=1)
    second = search_result(url="https://example.com/good", rank=2)
    bad_page = page(requested_url=str(first.url), final_url="https://example.com/bad-final")
    good_page = page(requested_url=str(second.url), final_url="https://example.com/final")

    result = execute_default(
        search_results=[first, second],
        fetch_results={str(first.url): bad_page, str(second.url): good_page},
        extraction_results={
            str(bad_page.final_url): EmptyExtractedContentError("empty"),
            str(good_page.final_url): document(source_url=str(good_page.final_url)),
        },
        segmentation_results={str(good_page.final_url): [passage(source_url=str(good_page.final_url))]},
        candidate_results={"passage_test": [candidate()]},
        verification_results={"passage_test": [verification()]},
        limits=ResearchExecutionLimits(max_search_results=2, max_pages=2, max_passages=2),
    )

    assert len(result.issues) == 1
    assert result.facts == [fact()]


def test_search_provider_failure_raises_search_error_and_stops_downstream() -> None:
    executor, _, page_fetcher, content_extractor, *_ = executor_components(
        search_error=ResearchTransportError("https://search.local")
    )

    with pytest.raises(ResearchExecutionSearchError) as exc_info:
        executor.execute(planned_query())

    assert isinstance(exc_info.value.__cause__, ResearchTransportError)
    assert "https://search.local" not in str(exc_info.value)
    assert page_fetcher.urls == []
    assert content_extractor.pages == []


@pytest.mark.parametrize(
    "promotion_error",
    [
        FactPromotionIntegrityError("internal mismatch"),
        FactPromotionEligibilityError("not supported"),
    ],
)
def test_promotion_failures_are_fatal_integrity_errors(
    promotion_error: Exception,
) -> None:
    executor, *_ = executor_components(
        promotion_results={"candidate_test": promotion_error}
    )

    with pytest.raises(ResearchExecutionIntegrityError):
        executor.execute(planned_query())


def test_promotion_integrity_failure_not_converted_to_issue() -> None:
    executor, *_ = executor_components(
        promotion_results={"candidate_test": FactPromotionIntegrityError("internal mismatch")}
    )

    with pytest.raises(ResearchExecutionIntegrityError):
        executor.execute(planned_query())


def test_unexpected_programming_exception_not_swallowed() -> None:
    executor, *_ = executor_components(
        extraction_results={"https://example.com/final": RuntimeError("bug")}
    )

    with pytest.raises(RuntimeError):
        executor.execute(planned_query())


def test_no_blanket_exception_path() -> None:
    executor, *_ = executor_components(
        candidate_results={"passage_test": AssertionError("programmer bug")}
    )

    with pytest.raises(AssertionError):
        executor.execute(planned_query())


def test_pipeline_objects_not_mutated() -> None:
    source_page = page()
    source_passage = passage()
    source_candidate = candidate()
    source_verification = verification()
    before_page = source_page.model_dump(mode="json")
    before_passage = source_passage.model_dump(mode="json")
    before_candidate = source_candidate.model_dump(mode="json")
    before_verification = source_verification.model_dump(mode="json")

    execute_default(
        fetch_results={"https://example.com/result": source_page},
        segmentation_results={str(source_page.final_url): [source_passage]},
        candidate_results={source_passage.passage_id: [source_candidate]},
        verification_results={source_passage.passage_id: [source_verification]},
    )

    assert source_page.model_dump(mode="json") == before_page
    assert source_passage.model_dump(mode="json") == before_passage
    assert source_candidate.model_dump(mode="json") == before_candidate
    assert source_verification.model_dump(mode="json") == before_verification


def test_no_real_http_ollama_sqlite_filesystem_subprocess_sleep_or_environment_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("http")),
    )
    monkeypatch.setattr(
        sqlite3,
        "connect",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("sqlite")),
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("subprocess")),
    )
    monkeypatch.setattr(
        time,
        "sleep",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("sleep")),
    )
    monkeypatch.setenv("OUTREACH_RESEARCH_EXECUTION_SENTINEL", "before")
    original_open = builtins.open

    def blocked_open(*args: object, **kwargs: object) -> object:
        mode = args[1] if len(args) > 1 else kwargs.get("mode", "r")
        if isinstance(mode, str) and any(flag in mode for flag in ("w", "a", "x", "+")):
            raise AssertionError("filesystem write")
        return original_open(*args, **kwargs)

    monkeypatch.setattr(builtins, "open", blocked_open)

    result = execute_default()

    assert result.facts
    assert os.environ["OUTREACH_RESEARCH_EXECUTION_SENTINEL"] == "before"


def test_no_plan_level_runner_or_full_plan_execution_surface() -> None:
    executor, *_ = executor_components()

    assert not hasattr(executor, "execute_plan")
    assert not hasattr(executor, "run_plan")


def test_executor_protocol_shape() -> None:
    executor, *_ = executor_components()
    typed_executor: ResearchQueryExecutor = executor

    assert typed_executor.execute(planned_query()).query_id == "search_query_test"


def test_no_knowledge_pack_synthesis_persistence_migration_api_or_n8n_fields() -> None:
    assert {
        "niche_pack",
        "source_evidence",
        "database",
        "migration",
        "route",
        "workflow",
    }.isdisjoint(ResearchQueryExecutionResult.model_fields)


def test_no_inference_record_synthesis() -> None:
    result = execute_default(
        verification_results={
            "passage_test": [
                verification(verdict=VerificationVerdict.INFERENCE_OR_OVERREACH)
            ]
        }
    )

    assert result.facts == []


def test_no_new_dependency_surface() -> None:
    import outreach_mvp.intelligence.research_execution as module

    assert not hasattr(module, "httpx")
    assert not hasattr(module, "sqlite3")


def test_candidate_extraction_error_export_preserves_ollama_import_path() -> None:
    from outreach_mvp.intelligence.ollama import (
        EvidenceCandidateExtractionError as OllamaImportPath,
    )

    assert OllamaImportPath is EvidenceCandidateExtractionError


def execute_two_pages(*, limits: ResearchExecutionLimits) -> ResearchQueryExecutionResult:
    executor, *_ = two_page_components(limits=limits)
    return executor.execute(planned_query())


def two_page_components(
    *,
    limits: ResearchExecutionLimits,
) -> tuple[
    SequentialResearchQueryExecutor,
    FakeSearchProvider,
    FakePageFetcher,
    FakeContentExtractor,
    FakePassageSegmenter,
    FakeCandidateExtractor,
    FakeCandidateVerifier,
    FakeFactPromoter,
]:
    first = search_result(url="https://example.com/one", rank=1)
    second = search_result(url="https://example.com/two", rank=2)
    first_page = page(
        requested_url=str(first.url),
        final_url="https://example.com/one-final",
    )
    second_page = page(
        requested_url=str(second.url),
        final_url="https://example.com/two-final",
    )
    first_doc = document(source_url=str(first_page.final_url))
    second_doc = document(source_url=str(second_page.final_url))
    first_passage = passage(passage_id="passage_one", source_url=str(first_page.final_url))
    second_passage = passage(passage_id="passage_two", source_url=str(second_page.final_url))
    return executor_components(
        search_results=[first, second],
        fetch_results={str(first.url): first_page, str(second.url): second_page},
        extraction_results={
            str(first_page.final_url): first_doc,
            str(second_page.final_url): second_doc,
        },
        segmentation_results={
            str(first_doc.source_url): [first_passage],
            str(second_doc.source_url): [second_passage],
        },
        candidate_results={"passage_one": [], "passage_two": []},
        verification_results={"passage_one": [], "passage_two": []},
        limits=limits,
    )


def test_fact_promoter_protocol_can_be_injected() -> None:
    class StaticPromoter:
        def promote(
            self,
            page: RetrievedPage,
            passage: ResearchPassage,
            candidate: EvidenceCandidate,
            verification: CandidateVerificationResult,
        ) -> FactEvidenceRecord:
            del page, passage, candidate, verification
            return fact(fact_id="fact_static")

    promoter: FactEvidencePromoter = StaticPromoter()
    executor, search_provider, fetcher, extractor, segmenter, candidate_extractor, verifier, _ = (
        executor_components()
    )
    executor = SequentialResearchQueryExecutor(
        search_provider=search_provider,
        page_fetcher=fetcher,
        content_extractor=extractor,
        passage_segmenter=segmenter,
        candidate_extractor=candidate_extractor,
        candidate_verifier=verifier,
        fact_promoter=promoter,
    )

    assert executor.execute(planned_query()).facts[0].id == "fact_static"
