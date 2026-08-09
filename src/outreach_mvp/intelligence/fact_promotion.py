"""Deterministic promotion of verified candidates to canonical FACT evidence."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from typing import Protocol

from outreach_mvp.intelligence.evidence_candidates import EvidenceCandidate
from outreach_mvp.intelligence.verification import (
    CandidateVerificationResult,
    VerificationVerdict,
)
from outreach_mvp.models.evidence import (
    EvidenceClassification,
    FactEvidenceRecord,
    SourceEvidence,
)
from outreach_mvp.research.contract import RetrievedPage
from outreach_mvp.research.passages import ResearchPassage


FACT_EVIDENCE_ID_VERSION = "fact-evidence-promotion-v1"
FACT_EVIDENCE_ID_PREFIX = "fact"
FACT_EVIDENCE_ID_DIGEST_CHARS = 24
PUBLIC_WEB_PAGE_SOURCE_TYPE = "public_web_page"


class FactPromotionError(Exception):
    """Base error for deterministic FACT evidence promotion."""


class FactPromotionEligibilityError(FactPromotionError, ValueError):
    """Raised when a verified candidate is not eligible for FACT promotion."""


class FactPromotionIntegrityError(FactPromotionError, ValueError):
    """Raised when the supplied provenance chain is internally inconsistent."""


class FactEvidencePromoter(Protocol):
    """Provider-independent interface for deterministic FACT promotion."""

    def promote(
        self,
        page: RetrievedPage,
        passage: ResearchPassage,
        candidate: EvidenceCandidate,
        verification: CandidateVerificationResult,
    ) -> FactEvidenceRecord:
        ...


class DeterministicFactPromoter:
    """Promote a SUPPORTED_FACT candidate without model, network, or DB activity."""

    def promote(
        self,
        page: RetrievedPage,
        passage: ResearchPassage,
        candidate: EvidenceCandidate,
        verification: CandidateVerificationResult,
    ) -> FactEvidenceRecord:
        validate_fact_promotion_inputs(page, passage, candidate, verification)
        source = SourceEvidence(
            url=page.final_url,
            source_type=PUBLIC_WEB_PAGE_SOURCE_TYPE,
            retrieved_at=page.retrieved_at,
            evidence_text=candidate.supporting_text,
        )
        return FactEvidenceRecord(
            id=fact_evidence_id_for(
                source_url=page.final_url,
                retrieved_at=page.retrieved_at,
                claim=candidate.claim,
                evidence_text=candidate.supporting_text,
            ),
            classification=EvidenceClassification.FACT,
            claim=candidate.claim,
            source=source,
            based_on=[],
            rationale=None,
            confidence=verification.confidence,
        )


def promote_fact_candidate(
    page: RetrievedPage,
    passage: ResearchPassage,
    candidate: EvidenceCandidate,
    verification: CandidateVerificationResult,
) -> FactEvidenceRecord:
    """Promote one verified candidate to a canonical FactEvidenceRecord."""

    return DeterministicFactPromoter().promote(page, passage, candidate, verification)


def validate_fact_promotion_inputs(
    page: RetrievedPage,
    passage: ResearchPassage,
    candidate: EvidenceCandidate,
    verification: CandidateVerificationResult,
) -> None:
    """Validate the page/passage/candidate/verification provenance chain."""

    if verification.verdict is not VerificationVerdict.SUPPORTED_FACT:
        raise FactPromotionEligibilityError("only SUPPORTED_FACT candidates can promote")
    if candidate.passage_id != passage.passage_id:
        raise FactPromotionIntegrityError("candidate passage_id does not match passage")
    if verification.candidate_id != candidate.candidate_id:
        raise FactPromotionIntegrityError("verification candidate_id does not match candidate")
    if verification.passage_id != passage.passage_id:
        raise FactPromotionIntegrityError("verification passage_id does not match passage")
    if candidate.supporting_text not in passage.text:
        raise FactPromotionIntegrityError(
            "candidate supporting_text is not an exact passage substring"
        )
    if _url_text(page.final_url) != _url_text(passage.source_url):
        raise FactPromotionIntegrityError("retrieved page final_url does not match passage source_url")
    if not isinstance(page.retrieved_at, datetime) or page.retrieved_at.tzinfo is None:
        raise FactPromotionIntegrityError("retrieved_at must be timezone-aware")
    if page.retrieved_at.utcoffset() is None:
        raise FactPromotionIntegrityError("retrieved_at must be timezone-aware")


def fact_evidence_id_for(
    *,
    source_url: object,
    retrieved_at: datetime,
    claim: str,
    evidence_text: str,
) -> str:
    """Generate a deterministic canonical FACT evidence ID."""

    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            [
                FACT_EVIDENCE_ID_VERSION,
                EvidenceClassification.FACT.value,
                _url_text(source_url),
                retrieved_at.isoformat(),
                claim,
                evidence_text,
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    return f"{FACT_EVIDENCE_ID_PREFIX}_{digest.hexdigest()[:FACT_EVIDENCE_ID_DIGEST_CHARS]}"


def _url_text(value: object) -> str:
    return str(value)
