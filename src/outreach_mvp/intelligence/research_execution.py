"""Sequential execution of one planned research search query."""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, field_validator, model_validator

from outreach_mvp.intelligence.evidence_candidates import (
    EvidenceCandidate,
    EvidenceCandidateExtractionError,
    EvidenceCandidateExtractor,
)
from outreach_mvp.intelligence.fact_promotion import (
    FactEvidencePromoter,
    FactPromotionEligibilityError,
    FactPromotionIntegrityError,
)
from outreach_mvp.intelligence.research_plan import SearchQuery
from outreach_mvp.intelligence.verification import (
    CandidateVerificationResult,
    EvidenceCandidateVerifier,
    EvidenceVerificationError,
    VerificationVerdict,
)
from outreach_mvp.models.evidence import FactEvidenceRecord
from outreach_mvp.research.contract import (
    PageFetcher,
    RetrievedPage,
    SearchProvider,
    SearchRequest,
)
from outreach_mvp.research.extraction import ContentExtractionError, ContentExtractor
from outreach_mvp.research.fetcher import ResearchAcquisitionError
from outreach_mvp.research.passages import (
    PassageSegmentationError,
    PassageSegmenter,
    ResearchPassage,
)


DEFAULT_MAX_SEARCH_RESULTS = 3
DEFAULT_MAX_PAGES = 2
DEFAULT_MAX_PASSAGES = 2
MAX_SEARCH_RESULTS_UPPER_BOUND = 10
MAX_PAGES_UPPER_BOUND = 10
MAX_PASSAGES_UPPER_BOUND = 20


class ResearchExecutionStage(StrEnum):
    FETCH = "FETCH"
    EXTRACTION = "EXTRACTION"
    SEGMENTATION = "SEGMENTATION"
    CANDIDATE_EXTRACTION = "CANDIDATE_EXTRACTION"
    VERIFICATION = "VERIFICATION"


class ResearchExecutionIssueKind(StrEnum):
    FETCH_FAILED = "FETCH_FAILED"
    EXTRACTION_FAILED = "EXTRACTION_FAILED"
    SEGMENTATION_FAILED = "SEGMENTATION_FAILED"
    CANDIDATE_EXTRACTION_FAILED = "CANDIDATE_EXTRACTION_FAILED"
    VERIFICATION_FAILED = "VERIFICATION_FAILED"


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ResearchExecutionLimits(_StrictModel):
    """Bound one SearchQuery execution to protect local CPU/model runtime."""

    max_search_results: int = Field(
        default=DEFAULT_MAX_SEARCH_RESULTS,
        ge=1,
        le=MAX_SEARCH_RESULTS_UPPER_BOUND,
    )
    max_pages: int = Field(
        default=DEFAULT_MAX_PAGES,
        ge=1,
        le=MAX_PAGES_UPPER_BOUND,
    )
    max_passages: int = Field(
        default=DEFAULT_MAX_PASSAGES,
        ge=1,
        le=MAX_PASSAGES_UPPER_BOUND,
    )

    @model_validator(mode="after")
    def max_pages_must_not_exceed_search_results(self) -> ResearchExecutionLimits:
        if self.max_pages > self.max_search_results:
            raise ValueError("max_pages must be less than or equal to max_search_results")
        return self


class ResearchExecutionIssue(_StrictModel):
    """Sanitized recoverable issue from one page or passage processing stage."""

    stage: ResearchExecutionStage
    kind: ResearchExecutionIssueKind
    source_url: AnyHttpUrl | None = None
    passage_id: str | None = Field(default=None, max_length=128)

    @field_validator("passage_id")
    @classmethod
    def passage_id_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("passage_id must not be blank")
        return value


class ResearchQueryExecutionResult(_StrictModel):
    """Bounded result of executing exactly one planned SearchQuery."""

    query_id: str
    query: str
    search_results_received: int = Field(ge=0)
    pages_attempted: int = Field(ge=0)
    pages_processed: int = Field(ge=0)
    passages_processed: int = Field(ge=0)
    candidates_extracted: int = Field(ge=0)
    candidates_verified: int = Field(ge=0)
    facts: list[FactEvidenceRecord] = Field(default_factory=list)
    issues: list[ResearchExecutionIssue] = Field(default_factory=list)

    @field_validator("query_id", "query")
    @classmethod
    def required_strings_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("field must not be blank")
        return value

    @model_validator(mode="after")
    def counters_must_be_internally_consistent(self) -> ResearchQueryExecutionResult:
        if self.pages_processed > self.pages_attempted:
            raise ValueError("pages_processed must not exceed pages_attempted")
        if self.candidates_verified > self.candidates_extracted:
            raise ValueError("candidates_verified must not exceed candidates_extracted")
        if len(self.facts) > self.candidates_verified:
            raise ValueError("facts count must not exceed candidates_verified")
        return self


class ResearchExecutionError(Exception):
    """Base error for one-query research execution failures."""


class ResearchExecutionSearchError(ResearchExecutionError):
    """Raised when a search provider cannot execute the query."""

    def __init__(self) -> None:
        super().__init__("Search provider failed during research query execution")


class ResearchExecutionIntegrityError(ResearchExecutionError):
    """Raised when internal pipeline invariants are violated."""

    def __init__(self, message: str = "Research execution integrity failure") -> None:
        super().__init__(message)


class ResearchQueryExecutor(Protocol):
    def execute(self, query: SearchQuery) -> ResearchQueryExecutionResult:
        ...


class SequentialResearchQueryExecutor:
    """Sequentially execute one SearchQuery through injected research components."""

    def __init__(
        self,
        *,
        search_provider: SearchProvider,
        page_fetcher: PageFetcher,
        content_extractor: ContentExtractor,
        passage_segmenter: PassageSegmenter,
        candidate_extractor: EvidenceCandidateExtractor,
        candidate_verifier: EvidenceCandidateVerifier,
        fact_promoter: FactEvidencePromoter,
        limits: ResearchExecutionLimits | None = None,
    ) -> None:
        self._search_provider = search_provider
        self._page_fetcher = page_fetcher
        self._content_extractor = content_extractor
        self._passage_segmenter = passage_segmenter
        self._candidate_extractor = candidate_extractor
        self._candidate_verifier = candidate_verifier
        self._fact_promoter = fact_promoter
        self._limits = limits or ResearchExecutionLimits()

    def execute(self, query: SearchQuery) -> ResearchQueryExecutionResult:
        search_request = SearchRequest(
            query=query.query,
            max_results=self._limits.max_search_results,
        )
        try:
            provider_results = self._search_provider.search(search_request)
        except ResearchAcquisitionError as exc:
            raise ResearchExecutionSearchError() from exc

        search_results = provider_results[: self._limits.max_search_results]
        state = _ExecutionState(
            query=query,
            search_results_received=len(search_results),
        )
        processed_final_urls: set[str] = set()

        for result in search_results:
            if (
                state.pages_processed >= self._limits.max_pages
                or state.passages_processed >= self._limits.max_passages
            ):
                break

            state.pages_attempted += 1
            try:
                page = self._page_fetcher.fetch(str(result.url))
            except ResearchAcquisitionError:
                state.issues.append(
                    ResearchExecutionIssue(
                        stage=ResearchExecutionStage.FETCH,
                        kind=ResearchExecutionIssueKind.FETCH_FAILED,
                        source_url=result.url,
                    )
                )
                continue

            final_url = str(page.final_url)
            if final_url in processed_final_urls:
                continue
            processed_final_urls.add(final_url)

            if state.pages_processed >= self._limits.max_pages:
                break

            self._process_page(page, state)

        return state.result()

    def _process_page(self, page: RetrievedPage, state: _ExecutionState) -> None:
        try:
            document = self._content_extractor.extract(page)
        except ContentExtractionError:
            state.issues.append(
                ResearchExecutionIssue(
                    stage=ResearchExecutionStage.EXTRACTION,
                    kind=ResearchExecutionIssueKind.EXTRACTION_FAILED,
                    source_url=page.final_url,
                )
            )
            return

        try:
            passages = self._passage_segmenter.segment(document)
        except PassageSegmentationError:
            state.issues.append(
                ResearchExecutionIssue(
                    stage=ResearchExecutionStage.SEGMENTATION,
                    kind=ResearchExecutionIssueKind.SEGMENTATION_FAILED,
                    source_url=page.final_url,
                )
            )
            return

        state.pages_processed += 1
        for passage in passages:
            if state.passages_processed >= self._limits.max_passages:
                break
            self._process_passage(page, passage, state)

    def _process_passage(
        self,
        page: RetrievedPage,
        passage: ResearchPassage,
        state: _ExecutionState,
    ) -> None:
        state.passages_processed += 1
        try:
            candidates = self._candidate_extractor.extract(passage)
        except EvidenceCandidateExtractionError:
            state.issues.append(
                ResearchExecutionIssue(
                    stage=ResearchExecutionStage.CANDIDATE_EXTRACTION,
                    kind=ResearchExecutionIssueKind.CANDIDATE_EXTRACTION_FAILED,
                    source_url=page.final_url,
                    passage_id=passage.passage_id,
                )
            )
            return

        state.candidates_extracted += len(candidates)
        if not candidates:
            return
        candidates_by_id = _candidate_lookup_for_passage(passage, candidates)

        try:
            verification_results = self._candidate_verifier.verify(passage, candidates)
        except (EvidenceVerificationError, EvidenceCandidateExtractionError):
            state.issues.append(
                ResearchExecutionIssue(
                    stage=ResearchExecutionStage.VERIFICATION,
                    kind=ResearchExecutionIssueKind.VERIFICATION_FAILED,
                    source_url=page.final_url,
                    passage_id=passage.passage_id,
                )
            )
            return

        _validate_verification_results(
            passage=passage,
            candidates_by_id=candidates_by_id,
            verification_results=verification_results,
        )
        state.candidates_verified += len(verification_results)
        for verification in verification_results:
            if verification.verdict is not VerificationVerdict.SUPPORTED_FACT:
                continue
            candidate = candidates_by_id[verification.candidate_id]
            try:
                fact = self._fact_promoter.promote(
                    page,
                    passage,
                    candidate,
                    verification,
                )
            except (FactPromotionIntegrityError, FactPromotionEligibilityError) as exc:
                raise ResearchExecutionIntegrityError() from exc
            state.add_fact(fact)


def _candidate_lookup_for_passage(
    passage: ResearchPassage,
    candidates: list[EvidenceCandidate],
) -> dict[str, EvidenceCandidate]:
    candidates_by_id: dict[str, EvidenceCandidate] = {}
    for candidate in candidates:
        if candidate.passage_id != passage.passage_id:
            raise ResearchExecutionIntegrityError(
                "Extracted candidate passage_id does not match current passage"
            )
        if candidate.candidate_id in candidates_by_id:
            raise ResearchExecutionIntegrityError("Extracted candidate IDs must be unique")
        candidates_by_id[candidate.candidate_id] = candidate
    return candidates_by_id


def _validate_verification_results(
    *,
    passage: ResearchPassage,
    candidates_by_id: dict[str, EvidenceCandidate],
    verification_results: list[CandidateVerificationResult],
) -> None:
    result_ids: set[str] = set()
    for verification in verification_results:
        if verification.passage_id != passage.passage_id:
            raise ResearchExecutionIntegrityError(
                "Verification result passage_id does not match current passage"
            )
        if verification.candidate_id in result_ids:
            raise ResearchExecutionIntegrityError("Verification result candidate IDs must be unique")
        result_ids.add(verification.candidate_id)

    expected_ids = set(candidates_by_id)
    if result_ids != expected_ids:
        raise ResearchExecutionIntegrityError(
            "Verification results must contain exactly one result per candidate"
        )


class _ExecutionState:
    def __init__(self, *, query: SearchQuery, search_results_received: int) -> None:
        self.query = query
        self.search_results_received = search_results_received
        self.pages_attempted = 0
        self.pages_processed = 0
        self.passages_processed = 0
        self.candidates_extracted = 0
        self.candidates_verified = 0
        self.facts: list[FactEvidenceRecord] = []
        self.issues: list[ResearchExecutionIssue] = []
        self._facts_by_id: dict[str, FactEvidenceRecord] = {}

    def add_fact(self, fact: FactEvidenceRecord) -> None:
        existing = self._facts_by_id.get(fact.id)
        if existing is not None:
            if existing.model_dump(mode="json") != fact.model_dump(mode="json"):
                raise ResearchExecutionIntegrityError(
                    "Duplicate fact ID has conflicting payload"
                )
            return
        self._facts_by_id[fact.id] = fact
        self.facts.append(fact)

    def result(self) -> ResearchQueryExecutionResult:
        return ResearchQueryExecutionResult(
            query_id=self.query.query_id,
            query=self.query.query,
            search_results_received=self.search_results_received,
            pages_attempted=self.pages_attempted,
            pages_processed=self.pages_processed,
            passages_processed=self.passages_processed,
            candidates_extracted=self.candidates_extracted,
            candidates_verified=self.candidates_verified,
            facts=self.facts,
            issues=self.issues,
        )
