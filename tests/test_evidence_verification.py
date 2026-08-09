from __future__ import annotations

from collections.abc import Sequence

from pydantic import ValidationError
import pytest

from outreach_mvp.intelligence.evidence_candidates import EvidenceCandidate
from outreach_mvp.intelligence.verification import (
    DEFAULT_MAX_RATIONALE_CHARS,
    DEFAULT_MAX_VERIFICATION_CANDIDATES,
    CandidateVerificationResult,
    EvidenceCandidateVerifier,
    EvidenceVerificationInputError,
    VerificationVerdict,
    build_verification_results,
    item_key_for_index,
    model_verification_items,
    raw_verification_response_json_schema,
    validate_verification_inputs,
)
from outreach_mvp.research.passages import ResearchPassage


PASSAGE_TEXT = (
    "ACME Heating says it offers furnace repair and emergency service. "
    "The company says it has 20 employees. "
    "The service may reduce costs. "
    "ACME serves customers in Dayton. "
    "Revenue rose after launching ads. "
    "The website has no online booking form."
)


def passage(
    *,
    passage_id: str = "passage_verify_1",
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


def candidate(
    *,
    candidate_id: str = "cand_alpha",
    passage_id: str = "passage_verify_1",
    claim: str = "ACME Heating says it offers furnace repair.",
    supporting_text: str = "ACME Heating says it offers furnace repair",
    confidence: float = 0.82,
) -> EvidenceCandidate:
    return EvidenceCandidate(
        candidate_id=candidate_id,
        passage_id=passage_id,
        claim=claim,
        supporting_text=supporting_text,
        confidence=confidence,
    )


def raw_result(
    *,
    item_key: str = "item_1",
    verdict: object = "SUPPORTED_FACT",
    rationale: object = "The quote directly states the claim.",
    confidence: object = 0.9,
) -> dict[str, object]:
    return {
        "item_key": item_key,
        "verdict": verdict,
        "rationale": rationale,
        "confidence": confidence,
    }


@pytest.mark.parametrize(
    "verdict",
    [
        VerificationVerdict.SUPPORTED_FACT,
        VerificationVerdict.INFERENCE_OR_OVERREACH,
        VerificationVerdict.REJECT,
    ],
)
def test_verification_result_valid_for_each_verdict(verdict: VerificationVerdict) -> None:
    result = CandidateVerificationResult(
        candidate_id="cand_alpha",
        passage_id="passage_verify_1",
        verdict=verdict,
        rationale="Concise rationale.",
        confidence=0.8,
    )

    assert result.verdict is verdict


def test_invalid_verdict_rejected() -> None:
    with pytest.raises(ValidationError):
        CandidateVerificationResult(
            candidate_id="cand_alpha",
            passage_id="passage_verify_1",
            verdict="FACT",
            rationale="Concise rationale.",
            confidence=0.8,
        )


@pytest.mark.parametrize("field", ["candidate_id", "passage_id", "rationale"])
def test_blank_verification_result_strings_rejected(field: str) -> None:
    payload = {
        "candidate_id": "cand_alpha",
        "passage_id": "passage_verify_1",
        "verdict": "SUPPORTED_FACT",
        "rationale": "Concise rationale.",
        "confidence": 0.8,
    }
    payload[field] = " "

    with pytest.raises(ValidationError):
        CandidateVerificationResult(**payload)


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_verification_result_confidence_is_bounded(confidence: float) -> None:
    with pytest.raises(ValidationError):
        CandidateVerificationResult(
            candidate_id="cand_alpha",
            passage_id="passage_verify_1",
            verdict="SUPPORTED_FACT",
            rationale="Concise rationale.",
            confidence=confidence,
        )


def test_verification_result_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        CandidateVerificationResult(
            candidate_id="cand_alpha",
            passage_id="passage_verify_1",
            verdict="SUPPORTED_FACT",
            rationale="Concise rationale.",
            confidence=0.8,
            classification="FACT",
        )


def test_verification_result_rationale_length_is_bounded() -> None:
    with pytest.raises(ValidationError):
        CandidateVerificationResult(
            candidate_id="cand_alpha",
            passage_id="passage_verify_1",
            verdict="SUPPORTED_FACT",
            rationale="x" * (DEFAULT_MAX_RATIONALE_CHARS + 1),
            confidence=0.8,
        )


def test_candidate_passage_id_mismatch_rejected_before_model() -> None:
    with pytest.raises(EvidenceVerificationInputError, match="passage_id"):
        validate_verification_inputs(
            passage(),
            [candidate(passage_id="other_passage")],
        )


def test_supporting_text_not_in_passage_rejected_before_model() -> None:
    with pytest.raises(EvidenceVerificationInputError, match="supporting_text"):
        validate_verification_inputs(
            passage(),
            [
                candidate(
                    supporting_text="not present in the source",
                )
            ],
        )


def test_duplicate_candidate_ids_rejected_before_model() -> None:
    candidates = [
        candidate(candidate_id="cand_duplicate"),
        candidate(
            candidate_id="cand_duplicate",
            claim="ACME says it has 20 employees.",
            supporting_text="The company says it has 20 employees",
        ),
    ]

    with pytest.raises(EvidenceVerificationInputError, match="unique"):
        validate_verification_inputs(passage(), candidates)


def test_too_many_candidates_rejected_before_model() -> None:
    candidates = [
        candidate(
            candidate_id=f"cand_{index}",
            supporting_text="emergency service",
        )
        for index in range(DEFAULT_MAX_VERIFICATION_CANDIDATES + 1)
    ]

    with pytest.raises(EvidenceVerificationInputError, match="max_candidates"):
        validate_verification_inputs(passage(), candidates)


def test_empty_candidates_are_valid_input() -> None:
    assert validate_verification_inputs(passage(), []) == []


def test_candidate_objects_are_not_mutated_by_input_validation() -> None:
    original = candidate()
    before = original.model_dump()

    validate_verification_inputs(passage(), [original])

    assert original.model_dump() == before


def test_model_items_include_only_transient_key_claim_and_supporting_text() -> None:
    items = model_verification_items([candidate(candidate_id="secret_candidate_id")])

    assert items == [
        {
            "item_key": "item_1",
            "claim": "ACME Heating says it offers furnace repair.",
            "supporting_text": "ACME Heating says it offers furnace repair",
        }
    ]


def test_model_item_keys_are_stable() -> None:
    assert item_key_for_index(1) == "item_1"
    assert item_key_for_index(2) == "item_2"


def test_invalid_item_key_index_fails() -> None:
    with pytest.raises(ValueError):
        item_key_for_index(0)


def test_schema_contains_results_max_items() -> None:
    schema = raw_verification_response_json_schema(max_candidates=3)

    assert schema["title"] == "RawVerificationResponse"
    assert schema["properties"]["results"]["maxItems"] == 3


def test_schema_contains_rationale_max_length() -> None:
    schema = raw_verification_response_json_schema(max_rationale_chars=123)

    assert schema["$defs"]["_RawVerificationItem"]["properties"]["rationale"][
        "maxLength"
    ] == 123


def test_schema_contains_confidence_bounds() -> None:
    schema = raw_verification_response_json_schema()
    confidence_schema = schema["$defs"]["_RawVerificationItem"]["properties"][
        "confidence"
    ]

    assert confidence_schema["minimum"] == 0.0
    assert confidence_schema["maximum"] == 1.0


def test_schema_contains_verdict_enum() -> None:
    schema = raw_verification_response_json_schema()

    assert set(schema["$defs"]["VerificationVerdict"]["enum"]) == {
        "SUPPORTED_FACT",
        "INFERENCE_OR_OVERREACH",
        "REJECT",
    }


def test_valid_raw_response_maps_to_verification_result() -> None:
    result = build_verification_results(
        passage(),
        [candidate()],
        {"results": [raw_result()]},
    )[0]

    assert result.candidate_id == "cand_alpha"
    assert result.passage_id == "passage_verify_1"
    assert result.verdict is VerificationVerdict.SUPPORTED_FACT


def test_transient_item_key_maps_back_to_real_candidate_id() -> None:
    candidates = [
        candidate(candidate_id="real_one"),
        candidate(
            candidate_id="real_two",
            claim="ACME serves customers in Dayton.",
            supporting_text="ACME serves customers in Dayton",
        ),
    ]

    results = build_verification_results(
        passage(),
        candidates,
        {
            "results": [
                raw_result(item_key="item_1"),
                raw_result(item_key="item_2", verdict="INFERENCE_OR_OVERREACH"),
            ]
        },
    )

    assert [result.candidate_id for result in results] == ["real_one", "real_two"]


def test_passage_id_always_comes_from_actual_passage() -> None:
    result = build_verification_results(
        passage(passage_id="actual_passage"),
        [candidate(passage_id="actual_passage")],
        {"results": [raw_result()]},
    )[0]

    assert result.passage_id == "actual_passage"


def test_output_order_may_differ_but_mapping_remains_input_order() -> None:
    candidates = [
        candidate(candidate_id="real_one"),
        candidate(
            candidate_id="real_two",
            claim="ACME serves customers in Dayton.",
            supporting_text="ACME serves customers in Dayton",
        ),
    ]

    results = build_verification_results(
        passage(),
        candidates,
        {
            "results": [
                raw_result(item_key="item_2", verdict="REJECT"),
                raw_result(item_key="item_1", verdict="SUPPORTED_FACT"),
            ]
        },
    )

    assert [result.candidate_id for result in results] == ["real_one", "real_two"]
    assert [result.verdict for result in results] == [
        VerificationVerdict.SUPPORTED_FACT,
        VerificationVerdict.REJECT,
    ]


def test_unknown_item_key_fails_response() -> None:
    with pytest.raises(ValueError, match="unknown"):
        build_verification_results(
            passage(),
            [candidate()],
            {"results": [raw_result(item_key="item_99")]},
        )


def test_duplicate_item_key_fails_response() -> None:
    candidates = [
        candidate(candidate_id="real_one"),
        candidate(
            candidate_id="real_two",
            claim="ACME serves customers in Dayton.",
            supporting_text="ACME serves customers in Dayton",
        ),
    ]

    with pytest.raises(ValueError, match="duplicate"):
        build_verification_results(
            passage(),
            candidates,
            {"results": [raw_result(item_key="item_1"), raw_result(item_key="item_1")]},
        )


def test_omitted_item_fails_response() -> None:
    candidates = [
        candidate(candidate_id="real_one"),
        candidate(
            candidate_id="real_two",
            claim="ACME serves customers in Dayton.",
            supporting_text="ACME serves customers in Dayton",
        ),
    ]

    with pytest.raises(ValueError, match="count"):
        build_verification_results(
            passage(),
            candidates,
            {"results": [raw_result(item_key="item_1")]},
        )


def test_extra_model_candidate_id_fails_whole_response() -> None:
    with pytest.raises(ValueError, match="invalid"):
        build_verification_results(
            passage(),
            [candidate()],
            {"results": [{**raw_result(), "candidate_id": "model_invented"}]},
        )


def test_extra_model_passage_id_fails_whole_response() -> None:
    with pytest.raises(ValueError, match="invalid"):
        build_verification_results(
            passage(),
            [candidate()],
            {"results": [{**raw_result(), "passage_id": "model_invented"}]},
        )


def test_wrong_raw_response_root_fails() -> None:
    with pytest.raises(ValueError, match="object"):
        build_verification_results(passage(), [candidate()], [])


def test_missing_results_fails() -> None:
    with pytest.raises(ValueError, match="missing results"):
        build_verification_results(passage(), [candidate()], {})


def test_results_wrong_type_fails() -> None:
    with pytest.raises(ValueError, match="list"):
        build_verification_results(passage(), [candidate()], {"results": {}})


def test_invalid_item_verdict_fails_whole_response() -> None:
    with pytest.raises(ValueError, match="invalid"):
        build_verification_results(
            passage(),
            [candidate()],
            {"results": [raw_result(verdict="FACT")]},
        )


def test_malformed_individual_verification_item_fails_whole_response() -> None:
    with pytest.raises(ValueError, match="invalid"):
        build_verification_results(
            passage(),
            [candidate()],
            {"results": [{"item_key": "item_1", "verdict": "SUPPORTED_FACT"}]},
        )


def test_overlong_raw_rationale_fails_safely() -> None:
    with pytest.raises(ValueError, match="invalid"):
        build_verification_results(
            passage(),
            [candidate()],
            {"results": [raw_result(rationale="x" * (DEFAULT_MAX_RATIONALE_CHARS + 1))]},
        )


def test_result_count_above_max_candidates_fails() -> None:
    with pytest.raises(ValueError, match="exceed"):
        build_verification_results(
            passage(),
            [candidate()],
            {"results": [raw_result(item_key="item_1"), raw_result(item_key="item_2")]},
            max_candidates=1,
        )


def test_verifier_protocol_shape() -> None:
    class StaticVerifier:
        def verify(
            self,
            passage: ResearchPassage,
            candidates: Sequence[EvidenceCandidate],
        ) -> list[CandidateVerificationResult]:
            del passage, candidates
            return []

    verifier: EvidenceCandidateVerifier = StaticVerifier()

    assert verifier.verify(passage(), []) == []


def test_verification_result_is_not_canonical_evidence_record() -> None:
    assert "classification" not in CandidateVerificationResult.model_fields
    assert "source" not in CandidateVerificationResult.model_fields
    assert "based_on" not in CandidateVerificationResult.model_fields
    assert set(CandidateVerificationResult.model_fields) == {
        "candidate_id",
        "passage_id",
        "verdict",
        "rationale",
        "confidence",
    }
