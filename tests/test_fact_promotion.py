from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
import os
import sqlite3
import time
import uuid

import pytest

from outreach_mvp.intelligence.evidence_candidates import EvidenceCandidate
from outreach_mvp.intelligence.fact_promotion import (
    FACT_EVIDENCE_ID_DIGEST_CHARS,
    FACT_EVIDENCE_ID_PREFIX,
    PUBLIC_WEB_PAGE_SOURCE_TYPE,
    DeterministicFactPromoter,
    FactEvidencePromoter,
    FactPromotionEligibilityError,
    FactPromotionError,
    FactPromotionIntegrityError,
    fact_evidence_id_for,
    promote_fact_candidate,
    validate_fact_promotion_inputs,
)
from outreach_mvp.intelligence.verification import (
    CandidateVerificationResult,
    VerificationVerdict,
)
from outreach_mvp.models.evidence import (
    EvidenceClassification,
    EvidenceRecordAdapter,
    FactEvidenceRecord,
    InferenceEvidenceRecord,
    evidence_record_json_schema,
    validate_evidence_record,
)
from outreach_mvp.research.contract import RetrievedPage
from outreach_mvp.research.passages import ResearchPassage


RETRIEVED_AT = datetime(2026, 8, 10, 9, 30, tzinfo=timezone.utc)
LATER_RETRIEVED_AT = datetime(2026, 8, 10, 10, 30, tzinfo=timezone.utc)
FINAL_URL = "https://example.test/final"
REQUESTED_URL = "http://example.test/start"
SUPPORTING_TEXT = " ACME Heating states it has operated since 2009. "
PASSAGE_TEXT = (
    "Intro text."
    f"{SUPPORTING_TEXT}"
    "The company says it offers emergency service."
)
PAGE_BODY = "PAGE BODY SHOULD NOT LEAK. " * 20


def page(
    *,
    requested_url: str = REQUESTED_URL,
    final_url: str = FINAL_URL,
    retrieved_at: datetime = RETRIEVED_AT,
    body: str = PAGE_BODY,
) -> RetrievedPage:
    return RetrievedPage(
        requested_url=requested_url,
        final_url=final_url,
        status_code=200,
        content_type="text/html",
        retrieved_at=retrieved_at,
        body=body,
        byte_count=len(body.encode("utf-8")),
    )


def passage(
    *,
    passage_id: str = "passage_fact_1",
    source_url: str = FINAL_URL,
    text: str = PASSAGE_TEXT,
) -> ResearchPassage:
    return ResearchPassage(
        passage_id=passage_id,
        source_url=source_url,
        source_title="ACME Heating",
        text=text,
        ordinal=1,
        start_char=0,
        end_char=len(text),
        source_content_type="text/html",
        source_character_count=len(text),
    )


def candidate(
    *,
    candidate_id: str = "candidate_fact_1",
    passage_id: str = "passage_fact_1",
    claim: str = "ACME Heating states it has operated since 2009.",
    supporting_text: str = SUPPORTING_TEXT,
    confidence: float = 0.42,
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
    candidate_id: str = "candidate_fact_1",
    passage_id: str = "passage_fact_1",
    verdict: VerificationVerdict = VerificationVerdict.SUPPORTED_FACT,
    confidence: float = 0.91,
    rationale: str = "The quote directly states the claim.",
) -> CandidateVerificationResult:
    return CandidateVerificationResult(
        candidate_id=candidate_id,
        passage_id=passage_id,
        verdict=verdict,
        rationale=rationale,
        confidence=confidence,
    )


def promoted_fact() -> FactEvidenceRecord:
    return promote_fact_candidate(page(), passage(), candidate(), verification())


def test_supported_fact_promotes_successfully() -> None:
    record = promoted_fact()

    assert isinstance(record, FactEvidenceRecord)


def test_resulting_object_is_actual_fact_evidence_record() -> None:
    assert type(promoted_fact()) is FactEvidenceRecord


def test_classification_is_fact() -> None:
    assert promoted_fact().classification is EvidenceClassification.FACT


def test_source_exists() -> None:
    assert promoted_fact().source is not None


def test_based_on_is_empty() -> None:
    assert promoted_fact().based_on == []


def test_canonical_record_passes_existing_evidence_validation() -> None:
    record = promoted_fact()

    assert validate_evidence_record(record.model_dump()) == record
    assert EvidenceRecordAdapter.validate_python(record) == record


@pytest.mark.parametrize(
    "verdict",
    [
        VerificationVerdict.INFERENCE_OR_OVERREACH,
        VerificationVerdict.REJECT,
    ],
)
def test_non_supported_verdicts_cannot_promote(verdict: VerificationVerdict) -> None:
    with pytest.raises(FactPromotionEligibilityError):
        promote_fact_candidate(page(), passage(), candidate(), verification(verdict=verdict))


def test_failure_is_typed_promotion_error() -> None:
    with pytest.raises(FactPromotionError):
        promote_fact_candidate(
            page(),
            passage(),
            candidate(),
            verification(verdict=VerificationVerdict.REJECT),
        )


def test_no_inference_record_is_created_for_inference_or_overreach() -> None:
    with pytest.raises(FactPromotionEligibilityError):
        promote_fact_candidate(
            page(),
            passage(),
            candidate(),
            verification(verdict=VerificationVerdict.INFERENCE_OR_OVERREACH),
        )

    assert not isinstance(promoted_fact(), InferenceEvidenceRecord)


def test_candidate_passage_mismatch_fails() -> None:
    with pytest.raises(FactPromotionIntegrityError, match="passage_id"):
        promote_fact_candidate(
            page(),
            passage(),
            candidate(passage_id="other_passage"),
            verification(),
        )


def test_verification_candidate_mismatch_fails() -> None:
    with pytest.raises(FactPromotionIntegrityError, match="candidate_id"):
        promote_fact_candidate(
            page(),
            passage(),
            candidate(),
            verification(candidate_id="other_candidate"),
        )


def test_verification_passage_mismatch_fails() -> None:
    with pytest.raises(FactPromotionIntegrityError, match="passage_id"):
        promote_fact_candidate(
            page(),
            passage(),
            candidate(),
            verification(passage_id="other_passage"),
        )


def test_exact_supporting_text_grounding_required() -> None:
    validate_fact_promotion_inputs(page(), passage(), candidate(), verification())


def test_altered_supporting_text_fails() -> None:
    with pytest.raises(FactPromotionIntegrityError, match="supporting_text"):
        promote_fact_candidate(
            page(),
            passage(),
            candidate(supporting_text="ACME Heating operated since 2009."),
            verification(),
        )


def test_passage_url_and_retrieved_page_final_url_mismatch_fails() -> None:
    with pytest.raises(FactPromotionIntegrityError, match="final_url"):
        promote_fact_candidate(
            page(final_url="https://example.test/final"),
            passage(source_url="https://example.test/other"),
            candidate(),
            verification(),
        )


def test_redirect_provenance_uses_final_url() -> None:
    record = promote_fact_candidate(
        page(requested_url="http://example.test/start", final_url="https://example.test/final"),
        passage(source_url="https://example.test/final"),
        candidate(),
        verification(),
    )

    assert str(record.source.url) == "https://example.test/final"


def test_requested_url_is_not_used_when_page_redirected() -> None:
    record = promote_fact_candidate(
        page(requested_url="https://example.test/requested", final_url=FINAL_URL),
        passage(source_url=FINAL_URL),
        candidate(),
        verification(),
    )

    assert str(record.source.url) == FINAL_URL
    assert str(record.source.url) != "https://example.test/requested"


def test_retrieved_at_comes_exactly_from_retrieved_page() -> None:
    record = promote_fact_candidate(
        page(retrieved_at=LATER_RETRIEVED_AT),
        passage(),
        candidate(),
        verification(),
    )

    assert record.source.retrieved_at is LATER_RETRIEVED_AT
    assert record.source.retrieved_at == LATER_RETRIEVED_AT


def test_timezone_aware_retrieved_at_retained() -> None:
    record = promoted_fact()

    assert record.source.retrieved_at.tzinfo is not None
    assert record.source.retrieved_at.utcoffset() is not None


def test_non_utc_aware_retrieved_at_works_and_is_preserved_exactly() -> None:
    offset_time = datetime(
        2026,
        8,
        10,
        17,
        45,
        tzinfo=timezone(timedelta(hours=8)),
    )

    record = promote_fact_candidate(
        page(retrieved_at=offset_time),
        passage(),
        candidate(),
        verification(),
    )

    assert record.source.retrieved_at is offset_time
    assert record.source.retrieved_at.utcoffset() == timedelta(hours=8)


def test_naive_retrieved_at_fails_when_constructed_corruptly() -> None:
    corrupt_page = RetrievedPage.model_construct(
        requested_url=REQUESTED_URL,
        final_url=FINAL_URL,
        status_code=200,
        content_type="text/html",
        retrieved_at=datetime(2026, 8, 10, 9, 30),
        body=PAGE_BODY,
        byte_count=len(PAGE_BODY.encode("utf-8")),
    )

    with pytest.raises(FactPromotionIntegrityError, match="retrieved_at"):
        promote_fact_candidate(corrupt_page, passage(), candidate(), verification())


def test_missing_retrieved_at_fails_when_constructed_corruptly() -> None:
    corrupt_page = RetrievedPage.model_construct(
        requested_url=REQUESTED_URL,
        final_url=FINAL_URL,
        status_code=200,
        content_type="text/html",
        retrieved_at=None,
        body=PAGE_BODY,
        byte_count=len(PAGE_BODY.encode("utf-8")),
    )

    with pytest.raises(FactPromotionIntegrityError, match="retrieved_at"):
        promote_fact_candidate(corrupt_page, passage(), candidate(), verification())


def test_no_current_time_substitution() -> None:
    very_old_time = datetime(2020, 1, 2, 3, 4, tzinfo=timezone.utc)

    record = promote_fact_candidate(
        page(retrieved_at=very_old_time),
        passage(),
        candidate(),
        verification(),
    )

    assert record.source.retrieved_at == very_old_time


def test_evidence_text_equals_candidate_supporting_text_exactly() -> None:
    record = promoted_fact()

    assert record.source.evidence_text == SUPPORTING_TEXT


def test_evidence_text_is_not_stripped() -> None:
    assert promoted_fact().source.evidence_text.startswith(" ")
    assert promoted_fact().source.evidence_text.endswith(" ")


def test_evidence_text_is_not_normalized() -> None:
    text = "ACME\tHeating   states it has operated since 2009."
    record = promote_fact_candidate(
        page(),
        passage(text=f"Prefix {text} suffix"),
        candidate(supporting_text=text),
        verification(),
    )

    assert record.source.evidence_text == text


def test_source_type_follows_phase0_public_web_convention() -> None:
    assert promoted_fact().source.source_type == PUBLIC_WEB_PAGE_SOURCE_TYPE


def test_source_url_is_correct() -> None:
    assert str(promoted_fact().source.url) == FINAL_URL


def test_source_retrieved_at_is_correct() -> None:
    assert promoted_fact().source.retrieved_at == RETRIEVED_AT


def test_canonical_claim_equals_candidate_claim() -> None:
    assert promoted_fact().claim == candidate().claim


def test_claim_is_not_rewritten() -> None:
    claim = "ACME Heating states it has operated since 2009."
    record = promote_fact_candidate(
        page(),
        passage(),
        candidate(claim=claim),
        verification(),
    )

    assert record.claim == claim


def test_attribution_is_not_added_or_removed_during_promotion() -> None:
    claim = "The company states it has operated since 2009."
    record = promote_fact_candidate(
        page(),
        passage(),
        candidate(claim=claim),
        verification(),
    )

    assert record.claim == claim


def test_fact_confidence_equals_verification_confidence() -> None:
    assert promoted_fact().confidence == verification().confidence


def test_candidate_confidence_is_not_mathematically_combined() -> None:
    record = promote_fact_candidate(
        page(),
        passage(),
        candidate(confidence=0.1),
        verification(confidence=0.9),
    )

    assert record.confidence == 0.9


@pytest.mark.parametrize("confidence", [0.0, 1.0])
def test_confidence_remains_within_canonical_schema_bounds(confidence: float) -> None:
    record = promote_fact_candidate(
        page(),
        passage(),
        candidate(),
        verification(confidence=confidence),
    )

    assert record.confidence == confidence


def test_id_is_deterministic() -> None:
    assert promoted_fact().id.startswith(f"{FACT_EVIDENCE_ID_PREFIX}_")
    assert len(promoted_fact().id) == len(f"{FACT_EVIDENCE_ID_PREFIX}_") + FACT_EVIDENCE_ID_DIGEST_CHARS


def test_identical_inputs_yield_same_id() -> None:
    assert promoted_fact().id == promoted_fact().id


def test_changed_claim_changes_id() -> None:
    first = promoted_fact()
    second = promote_fact_candidate(
        page(),
        passage(),
        candidate(claim="ACME Heating states it has operated since 2009"),
        verification(),
    )

    assert first.id != second.id


def test_changed_evidence_text_changes_id() -> None:
    first = promote_fact_candidate(
        page(),
        passage(text=f"{SUPPORTING_TEXT}alternate quote"),
        candidate(supporting_text=SUPPORTING_TEXT),
        verification(),
    )
    second = promote_fact_candidate(
        page(),
        passage(text=f"{SUPPORTING_TEXT}alternate quote"),
        candidate(supporting_text="alternate quote"),
        verification(),
    )

    assert first.id != second.id


def test_changed_final_url_changes_id() -> None:
    first = promoted_fact()
    second_url = "https://example.test/second"
    second = promote_fact_candidate(
        page(final_url=second_url),
        passage(source_url=second_url),
        candidate(),
        verification(),
    )

    assert first.id != second.id


def test_changed_retrieved_at_changes_id() -> None:
    first = promoted_fact()
    second = promote_fact_candidate(
        page(retrieved_at=LATER_RETRIEVED_AT),
        passage(),
        candidate(),
        verification(),
    )

    assert first.id != second.id


def test_evidence_text_leading_whitespace_changes_id() -> None:
    without_leading_space = fact_evidence_id_for(
        source_url=page().final_url,
        retrieved_at=page().retrieved_at,
        claim=candidate().claim,
        evidence_text="source text",
    )
    with_leading_space = fact_evidence_id_for(
        source_url=page().final_url,
        retrieved_at=page().retrieved_at,
        claim=candidate().claim,
        evidence_text=" source text",
    )

    assert without_leading_space != with_leading_space


def test_id_material_is_unambiguous_when_fields_contain_newlines() -> None:
    first = fact_evidence_id_for(
        source_url=page().final_url,
        retrieved_at=page().retrieved_at,
        claim="ab\nc",
        evidence_text="d",
    )
    second = fact_evidence_id_for(
        source_url=page().final_url,
        retrieved_at=page().retrieved_at,
        claim="ab",
        evidence_text="c\nd",
    )

    assert first != second


def test_id_helper_uses_same_strategy_as_promoter() -> None:
    assert promoted_fact().id == fact_evidence_id_for(
        source_url=page().final_url,
        retrieved_at=page().retrieved_at,
        claim=candidate().claim,
        evidence_text=candidate().supporting_text,
    )


def test_no_uuid_random_or_current_time_id_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(uuid, "uuid4", lambda: (_ for _ in ()).throw(AssertionError("uuid4")))

    assert promoted_fact().id == promoted_fact().id


def test_fact_structure_exactly_satisfies_current_schema() -> None:
    schema = evidence_record_json_schema()
    record = promoted_fact()

    assert schema["title"] == "EvidenceRecord"
    assert set(type(record.source).model_fields) == {
        "url",
        "source_type",
        "retrieved_at",
        "evidence_text",
    }


def test_no_inference_rationale_introduced() -> None:
    assert promoted_fact().rationale is None


def test_discriminated_evidence_adapter_accepts_result() -> None:
    assert EvidenceRecordAdapter.validate_python(promoted_fact()) == promoted_fact()


def test_source_evidence_structure_matches_phase0_contract() -> None:
    source = promoted_fact().source

    assert set(type(source).model_fields) == {
        "url",
        "source_type",
        "retrieved_at",
        "evidence_text",
    }


def test_zero_ollama_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    from outreach_mvp.intelligence.ollama import OllamaEvidenceCandidateExtractor
    from outreach_mvp.intelligence.ollama_verifier import OllamaEvidenceCandidateVerifier

    monkeypatch.setattr(
        OllamaEvidenceCandidateExtractor,
        "extract",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("ollama extract")),
    )
    monkeypatch.setattr(
        OllamaEvidenceCandidateVerifier,
        "verify",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("ollama verify")),
    )

    assert promoted_fact().classification is EvidenceClassification.FACT


def test_zero_http_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("http")),
    )

    assert promoted_fact().source.evidence_text == SUPPORTING_TEXT


def test_zero_sqlite_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sqlite3,
        "connect",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("sqlite")),
    )

    assert promoted_fact().based_on == []


def test_no_sleeps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        time,
        "sleep",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("sleep")),
    )

    assert promoted_fact().confidence == verification().confidence


def test_no_environment_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OUTREACH_FACT_PROMOTION_SENTINEL", "before")

    promoted_fact()

    assert os.environ["OUTREACH_FACT_PROMOTION_SENTINEL"] == "before"


def test_errors_do_not_contain_page_body() -> None:
    with pytest.raises(FactPromotionIntegrityError) as exc_info:
        promote_fact_candidate(
            page(body="SECRET PAGE BODY"),
            passage(source_url="https://example.test/other"),
            candidate(),
            verification(),
        )

    assert "SECRET PAGE BODY" not in str(exc_info.value)


def test_errors_do_not_contain_full_passage_text() -> None:
    with pytest.raises(FactPromotionIntegrityError) as exc_info:
        promote_fact_candidate(
            page(),
            passage(source_url="https://example.test/other"),
            candidate(),
            verification(),
        )

    assert PASSAGE_TEXT not in str(exc_info.value)


def test_errors_do_not_contain_full_evidence_text() -> None:
    secret_evidence = "SECRET EVIDENCE TEXT"

    with pytest.raises(FactPromotionIntegrityError) as exc_info:
        promote_fact_candidate(
            page(),
            passage(source_url="https://example.test/other", text=f"prefix {secret_evidence}"),
            candidate(supporting_text=secret_evidence),
            verification(),
        )

    assert secret_evidence not in str(exc_info.value)


def test_errors_do_not_leak_filesystem_path() -> None:
    path_text = r"C:\Users\cosmo\secret\file.txt"

    with pytest.raises(FactPromotionIntegrityError) as exc_info:
        promote_fact_candidate(
            page(body=path_text),
            passage(source_url="https://example.test/other"),
            candidate(),
            verification(),
        )

    assert path_text not in str(exc_info.value)


def test_retrieved_page_not_mutated() -> None:
    original = page()
    before = original.model_dump()

    promote_fact_candidate(original, passage(), candidate(), verification())

    assert original.model_dump() == before


def test_research_passage_not_mutated() -> None:
    original = passage()
    before = original.model_dump()

    promote_fact_candidate(page(), original, candidate(), verification())

    assert original.model_dump() == before


def test_evidence_candidate_not_mutated() -> None:
    original = candidate()
    before = original.model_dump()

    promote_fact_candidate(page(), passage(), original, verification())

    assert original.model_dump() == before


def test_candidate_verification_result_not_mutated() -> None:
    original = verification()
    before = original.model_dump()

    promote_fact_candidate(page(), passage(), candidate(), original)

    assert original.model_dump() == before


def test_no_inference_promotion_fields_present() -> None:
    record = promoted_fact()

    assert record.classification is EvidenceClassification.FACT
    assert record.based_on == []
    assert record.rationale is None


def test_fact_promoter_protocol_shape() -> None:
    class StaticPromoter:
        def promote(
            self,
            page: RetrievedPage,
            passage: ResearchPassage,
            candidate: EvidenceCandidate,
            verification: CandidateVerificationResult,
        ) -> FactEvidenceRecord:
            del page, passage, candidate, verification
            return promoted_fact()

    promoter: FactEvidencePromoter = StaticPromoter()

    assert promoter.promote(page(), passage(), candidate(), verification()).classification is EvidenceClassification.FACT


def test_deterministic_promoter_concrete_component() -> None:
    assert DeterministicFactPromoter().promote(
        page(),
        passage(),
        candidate(),
        verification(),
    ) == promoted_fact()


def test_single_candidate_scope_without_batch_orchestration() -> None:
    promoter = DeterministicFactPromoter()

    assert not hasattr(promoter, "promote_batch")


def test_no_new_source_provenance_is_invented() -> None:
    record = promoted_fact()

    assert str(record.source.url) == str(page().final_url)
    assert record.source.retrieved_at == page().retrieved_at
    assert record.source.evidence_text == candidate().supporting_text


def test_promoter_returns_only_fact_evidence_record_not_collection() -> None:
    record = promoted_fact()

    assert isinstance(record, FactEvidenceRecord)
    assert not isinstance(record, Sequence)


def test_no_filesystem_write_or_subprocess(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins
    import subprocess

    original_open = builtins.open

    def blocked_open(*args: object, **kwargs: object) -> object:
        mode = args[1] if len(args) > 1 else kwargs.get("mode", "r")
        if isinstance(mode, str) and any(flag in mode for flag in ("w", "a", "x", "+")):
            raise AssertionError("filesystem write")
        return original_open(*args, **kwargs)

    monkeypatch.setattr(builtins, "open", blocked_open)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("subprocess")),
    )

    assert promoted_fact().classification is EvidenceClassification.FACT
