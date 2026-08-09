from __future__ import annotations

from pydantic import ValidationError
import pytest

from outreach_mvp.intelligence.evidence_candidates import (
    DEFAULT_MAX_CANDIDATES,
    DEFAULT_MAX_CLAIM_CHARS,
    DEFAULT_MAX_SUPPORTING_TEXT_CHARS,
    EvidenceCandidate,
    EvidenceCandidateExtractor,
    build_evidence_candidates,
    candidate_id_for,
)
from outreach_mvp.models.evidence import FactEvidenceRecord, InferenceEvidenceRecord
from outreach_mvp.research.passages import ResearchPassage


PASSAGE_TEXT = (
    "ACME Heating says it offers furnace repair and emergency service. "
    "The company serves customers in Columbus. "
    "According to ACME, technicians are available on weekends."
)


def passage(
    *,
    passage_id: str = "passage_abc123",
    text: str = PASSAGE_TEXT,
) -> ResearchPassage:
    return ResearchPassage(
        passage_id=passage_id,
        source_url="https://example.test/acme",
        source_title="ACME Heating",
        text=text,
        ordinal=1,
        start_char=0,
        end_char=len(text),
        source_content_type="text/plain",
        source_character_count=len(text),
    )


def raw_candidate(
    *,
    claim: object = "ACME Heating offers furnace repair.",
    supporting_text: object = "offers furnace repair",
    confidence: object = 0.82,
) -> dict[str, object]:
    return {
        "claim": claim,
        "supporting_text": supporting_text,
        "confidence": confidence,
    }


def test_valid_evidence_candidate_passes() -> None:
    candidate = EvidenceCandidate(
        candidate_id="candidate_abc123",
        passage_id="passage_abc123",
        claim="ACME Heating offers furnace repair.",
        supporting_text="offers furnace repair",
        confidence=0.8,
    )

    assert candidate.candidate_id == "candidate_abc123"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("candidate_id", " "),
        ("passage_id", " "),
        ("claim", " "),
        ("supporting_text", " "),
    ],
)
def test_blank_required_candidate_strings_fail(field: str, value: str) -> None:
    payload = {
        "candidate_id": "candidate_abc123",
        "passage_id": "passage_abc123",
        "claim": "ACME Heating offers furnace repair.",
        "supporting_text": "offers furnace repair",
        "confidence": 0.8,
    }
    payload[field] = value

    with pytest.raises(ValidationError):
        EvidenceCandidate(**payload)


def test_confidence_below_zero_fails() -> None:
    with pytest.raises(ValidationError):
        EvidenceCandidate(
            candidate_id="candidate_abc123",
            passage_id="passage_abc123",
            claim="ACME Heating offers furnace repair.",
            supporting_text="offers furnace repair",
            confidence=-0.1,
        )


def test_confidence_above_one_fails() -> None:
    with pytest.raises(ValidationError):
        EvidenceCandidate(
            candidate_id="candidate_abc123",
            passage_id="passage_abc123",
            claim="ACME Heating offers furnace repair.",
            supporting_text="offers furnace repair",
            confidence=1.1,
        )


def test_extra_field_fails() -> None:
    with pytest.raises(ValidationError):
        EvidenceCandidate(
            candidate_id="candidate_abc123",
            passage_id="passage_abc123",
            claim="ACME Heating offers furnace repair.",
            supporting_text="offers furnace repair",
            confidence=0.8,
            classification="FACT",
        )


def test_claim_length_is_bounded() -> None:
    with pytest.raises(ValidationError):
        EvidenceCandidate(
            candidate_id="candidate_abc123",
            passage_id="passage_abc123",
            claim="x" * (DEFAULT_MAX_CLAIM_CHARS + 1),
            supporting_text="offers furnace repair",
            confidence=0.8,
        )


def test_supporting_text_length_is_bounded() -> None:
    with pytest.raises(ValidationError):
        EvidenceCandidate(
            candidate_id="candidate_abc123",
            passage_id="passage_abc123",
            claim="ACME Heating offers furnace repair.",
            supporting_text="x" * (DEFAULT_MAX_SUPPORTING_TEXT_CHARS + 1),
            confidence=0.8,
        )


def test_exact_supporting_substring_accepted() -> None:
    candidates = build_evidence_candidates(
        passage(),
        {"candidates": [raw_candidate()]},
    )

    assert len(candidates) == 1
    assert candidates[0].supporting_text == "offers furnace repair"


def test_invented_ellipsis_quote_rejected() -> None:
    candidates = build_evidence_candidates(
        passage(),
        {"candidates": [raw_candidate(supporting_text="...offers furnace repair...")]},
    )

    assert candidates == []


def test_paraphrased_supporting_text_rejected() -> None:
    candidates = build_evidence_candidates(
        passage(),
        {"candidates": [raw_candidate(supporting_text="provides furnace fixes")]},
    )

    assert candidates == []


def test_altered_capitalization_quote_rejected_if_not_exact() -> None:
    candidates = build_evidence_candidates(
        passage(),
        {"candidates": [raw_candidate(supporting_text="Offers Furnace Repair")]},
    )

    assert candidates == []


def test_valid_partial_exact_substring_accepted() -> None:
    candidates = build_evidence_candidates(
        passage(),
        {"candidates": [raw_candidate(supporting_text="emergency service")]},
    )

    assert candidates[0].supporting_text == "emergency service"


def test_candidate_from_wrong_quote_rejected() -> None:
    candidates = build_evidence_candidates(
        passage(),
        {"candidates": [raw_candidate(supporting_text="offers roof repair")]},
    )

    assert candidates == []


def test_some_invalid_candidates_do_not_discard_valid_candidates() -> None:
    candidates = build_evidence_candidates(
        passage(),
        {
            "candidates": [
                raw_candidate(supporting_text="...offers furnace repair..."),
                raw_candidate(supporting_text="offers furnace repair"),
            ]
        },
    )

    assert [candidate.supporting_text for candidate in candidates] == [
        "offers furnace repair"
    ]


def test_zero_surviving_candidates_returns_empty_list() -> None:
    candidates = build_evidence_candidates(
        passage(),
        {
            "candidates": [
                raw_candidate(supporting_text="not in source"),
                raw_candidate(claim=" ", supporting_text="offers furnace repair"),
            ]
        },
    )

    assert candidates == []


def test_accepted_supporting_text_is_not_mutated() -> None:
    text = "ACME says: 24/7 emergency service."
    supporting_text = "ACME says: 24/7 emergency service."

    candidates = build_evidence_candidates(
        passage(text=text),
        {"candidates": [raw_candidate(supporting_text=supporting_text)]},
    )

    assert candidates[0].supporting_text == supporting_text


def test_candidate_ids_deterministic() -> None:
    candidates = build_evidence_candidates(
        passage(),
        {"candidates": [raw_candidate()]},
    )

    assert candidates[0].candidate_id.startswith("candidate_")
    assert len(candidates[0].candidate_id) == len("candidate_") + 24


def test_same_candidate_and_passage_yields_same_id() -> None:
    first = build_evidence_candidates(passage(), {"candidates": [raw_candidate()]})
    second = build_evidence_candidates(passage(), {"candidates": [raw_candidate()]})

    assert first[0].candidate_id == second[0].candidate_id


def test_changing_claim_changes_id() -> None:
    first = candidate_id_for(
        passage_id="passage_1",
        claim="ACME offers furnace repair.",
        supporting_text="offers furnace repair",
    )
    second = candidate_id_for(
        passage_id="passage_1",
        claim="ACME advertises furnace repair.",
        supporting_text="offers furnace repair",
    )

    assert first != second


def test_changing_supporting_text_changes_id() -> None:
    first = candidate_id_for(
        passage_id="passage_1",
        claim="ACME offers furnace repair.",
        supporting_text="offers furnace repair",
    )
    second = candidate_id_for(
        passage_id="passage_1",
        claim="ACME offers furnace repair.",
        supporting_text="emergency service",
    )

    assert first != second


def test_changing_passage_changes_id() -> None:
    first = candidate_id_for(
        passage_id="passage_1",
        claim="ACME offers furnace repair.",
        supporting_text="offers furnace repair",
    )
    second = candidate_id_for(
        passage_id="passage_2",
        claim="ACME offers furnace repair.",
        supporting_text="offers furnace repair",
    )

    assert first != second


def test_duplicate_accepted_candidates_deduplicated() -> None:
    candidates = build_evidence_candidates(
        passage(),
        {"candidates": [raw_candidate(), raw_candidate()]},
    )

    assert len(candidates) == 1


def test_first_occurrence_preserved_when_deduplicating() -> None:
    candidates = build_evidence_candidates(
        passage(),
        {
            "candidates": [
                raw_candidate(confidence=0.21),
                raw_candidate(confidence=0.99),
            ]
        },
    )

    assert len(candidates) == 1
    assert candidates[0].confidence == 0.21


def test_invalid_raw_response_root_fails() -> None:
    with pytest.raises(ValueError):
        build_evidence_candidates(passage(), [])


def test_missing_raw_candidates_fails() -> None:
    with pytest.raises(ValueError):
        build_evidence_candidates(passage(), {})


def test_raw_candidates_wrong_type_fails() -> None:
    with pytest.raises(ValueError):
        build_evidence_candidates(passage(), {"candidates": {}})


def test_response_exceeding_max_candidate_count_is_bounded() -> None:
    with pytest.raises(ValueError, match="exceed max_candidates"):
        build_evidence_candidates(
            passage(),
            {
                "candidates": [
                    raw_candidate(supporting_text="offers furnace repair"),
                    raw_candidate(supporting_text="emergency service"),
                ]
            },
            max_candidates=1,
        )


def test_raw_candidate_with_invalid_field_type_is_discarded() -> None:
    candidates = build_evidence_candidates(
        passage(),
        {
            "candidates": [
                raw_candidate(claim=123, supporting_text="offers furnace repair"),
                raw_candidate(supporting_text="emergency service"),
            ]
        },
    )

    assert [candidate.supporting_text for candidate in candidates] == [
        "emergency service"
    ]


def test_missing_field_candidate_is_discarded() -> None:
    candidates = build_evidence_candidates(
        passage(),
        {
            "candidates": [
                raw_candidate(supporting_text="offers furnace repair"),
                {"claim": "Missing confidence", "supporting_text": "emergency service"},
                raw_candidate(supporting_text="technicians are available on weekends"),
            ]
        },
    )

    assert [candidate.supporting_text for candidate in candidates] == [
        "offers furnace repair",
        "technicians are available on weekends",
    ]


def test_out_of_range_confidence_candidate_is_discarded() -> None:
    candidates = build_evidence_candidates(
        passage(),
        {
            "candidates": [
                raw_candidate(supporting_text="offers furnace repair"),
                raw_candidate(supporting_text="emergency service", confidence=1.5),
                raw_candidate(supporting_text="technicians are available on weekends"),
            ]
        },
    )

    assert [candidate.supporting_text for candidate in candidates] == [
        "offers furnace repair",
        "technicians are available on weekends",
    ]


def test_over_length_raw_candidate_is_discarded() -> None:
    long_claim = "x" * (DEFAULT_MAX_CLAIM_CHARS + 1)

    candidates = build_evidence_candidates(
        passage(),
        {
            "candidates": [
                raw_candidate(claim=long_claim),
                raw_candidate(supporting_text="emergency service"),
            ]
        },
    )

    assert [candidate.supporting_text for candidate in candidates] == [
        "emergency service"
    ]


def test_over_length_supporting_text_raw_candidate_is_discarded() -> None:
    long_supporting_text = "x" * (DEFAULT_MAX_SUPPORTING_TEXT_CHARS + 1)

    candidates = build_evidence_candidates(
        passage(),
        {
            "candidates": [
                raw_candidate(supporting_text="offers furnace repair"),
                raw_candidate(supporting_text=long_supporting_text),
                raw_candidate(supporting_text="emergency service"),
            ]
        },
    )

    assert [candidate.supporting_text for candidate in candidates] == [
        "offers furnace repair",
        "emergency service",
    ]


def test_valid_candidates_surrounding_malformed_ones_survive() -> None:
    candidates = build_evidence_candidates(
        passage(),
        {
            "candidates": [
                raw_candidate(supporting_text="offers furnace repair"),
                raw_candidate(claim=123, supporting_text="bad candidate"),
                raw_candidate(supporting_text="technicians are available on weekends"),
            ]
        },
    )

    assert [candidate.supporting_text for candidate in candidates] == [
        "offers furnace repair",
        "technicians are available on weekends",
    ]


def test_more_than_max_candidates_fails_safely() -> None:
    with pytest.raises(ValueError, match="exceed max_candidates"):
        build_evidence_candidates(
            passage(),
            {"candidates": [raw_candidate()] * (DEFAULT_MAX_CANDIDATES + 1)},
        )


def test_passage_id_always_copied_from_input_passage() -> None:
    candidates = build_evidence_candidates(
        passage(passage_id="passage_actual"),
        {
            "candidates": [
                {
                    **raw_candidate(),
                    "passage_id": "passage_model_tried_to_invent",
                }
            ]
        },
    )

    assert candidates == []


def test_candidate_remains_distinct_from_evidence_record_type() -> None:
    assert "classification" not in EvidenceCandidate.model_fields
    assert "source" not in EvidenceCandidate.model_fields
    assert "based_on" not in EvidenceCandidate.model_fields
    assert set(EvidenceCandidate.model_fields).isdisjoint(
        {"classification", "source", "based_on", "rationale"}
    )
    assert "classification" in FactEvidenceRecord.model_fields
    assert "classification" in InferenceEvidenceRecord.model_fields


def test_extractor_protocol_shape() -> None:
    class StaticExtractor:
        def extract(self, passage: ResearchPassage) -> list[EvidenceCandidate]:
            del passage
            return []

    extractor: EvidenceCandidateExtractor = StaticExtractor()

    assert extractor.extract(passage()) == []
