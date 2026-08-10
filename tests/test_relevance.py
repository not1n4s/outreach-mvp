from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
import inspect

from pydantic import ValidationError
import pytest

import outreach_mvp.intelligence.relevance as relevance_module
from outreach_mvp.intelligence.relevance import (
    DEFAULT_MAX_RELEVANCE_FACTS,
    DEFAULT_MAX_RELEVANCE_RATIONALE_CHARS,
    FactRelevanceDecision,
    FactRelevanceEvaluator,
    FactRelevanceInputError,
    ResearchRelevanceContext,
    RelevanceVerdict,
    build_fact_relevance_decisions,
    model_relevance_items,
    raw_fact_relevance_response_json_schema,
    relevance_item_key_for_index,
    validate_relevance_inputs,
)
from outreach_mvp.intelligence.research_plan import ResearchArea
from outreach_mvp.models.evidence import EvidenceClassification, FactEvidenceRecord, SourceEvidence


NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def context(
    *,
    niche: str = "HVAC contractors",
    geography: str = "Ohio",
    area: ResearchArea = ResearchArea.ECONOMICS,
    question_id: str = "research_question_economics",
    question: str = "What pricing, cost, margin, seasonality, and recurring-revenue patterns are reported for HVAC contractors in Ohio?",
) -> ResearchRelevanceContext:
    return ResearchRelevanceContext(
        niche=niche,
        geography=geography,
        area=area,
        question_id=question_id,
        question=question,
    )


def fact(
    *,
    fact_id: str = "fact_001",
    claim: str = "The company charges a $99 diagnostic fee.",
    evidence_text: str = "The company charges a $99 diagnostic fee.",
    url: str = "https://example.test/source",
    confidence: float = 0.9,
) -> FactEvidenceRecord:
    return FactEvidenceRecord(
        id=fact_id,
        classification=EvidenceClassification.FACT,
        claim=claim,
        source=SourceEvidence(
            url=url,
            source_type="public_web_page",
            retrieved_at=NOW,
            evidence_text=evidence_text,
        ),
        based_on=[],
        rationale=None,
        confidence=confidence,
    )


def raw_decision(
    *,
    item_key: str = "item_1",
    verdict: object = "DIRECTLY_RELEVANT",
    confidence: object = 0.9,
    rationale: object = "The fact directly answers the economics question.",
) -> dict[str, object]:
    return {
        "item_key": item_key,
        "verdict": verdict,
        "confidence": confidence,
        "rationale": rationale,
    }


def test_valid_relevance_context() -> None:
    value = context()

    assert value.area is ResearchArea.ECONOMICS
    assert value.niche == "HVAC contractors"


@pytest.mark.parametrize("field", ["niche", "geography", "question_id", "question"])
def test_blank_relevance_context_strings_rejected(field: str) -> None:
    payload = context().model_dump(mode="python")
    payload[field] = " "

    with pytest.raises(ValidationError):
        ResearchRelevanceContext(**payload)


def test_extra_context_field_rejected() -> None:
    with pytest.raises(ValidationError):
        ResearchRelevanceContext(
            niche="HVAC contractors",
            geography="Ohio",
            area=ResearchArea.ECONOMICS,
            question_id="research_question_economics",
            question="What should be researched?",
            search_query="not allowed",
        )


@pytest.mark.parametrize(
    "verdict",
    [
        RelevanceVerdict.DIRECTLY_RELEVANT,
        RelevanceVerdict.SUPPORTING_CONTEXT,
        RelevanceVerdict.NOT_RELEVANT,
    ],
)
def test_valid_fact_relevance_decision_for_each_verdict(verdict: RelevanceVerdict) -> None:
    decision = FactRelevanceDecision(
        fact_id="fact_001",
        verdict=verdict,
        confidence=0.8,
        rationale="Concise relevance rationale.",
    )

    assert decision.verdict is verdict


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_relevance_decision_confidence_bounded(confidence: float) -> None:
    with pytest.raises(ValidationError):
        FactRelevanceDecision(
            fact_id="fact_001",
            verdict=RelevanceVerdict.DIRECTLY_RELEVANT,
            confidence=confidence,
            rationale="Concise rationale.",
        )


def test_blank_relevance_decision_rationale_rejected() -> None:
    with pytest.raises(ValidationError):
        FactRelevanceDecision(
            fact_id="fact_001",
            verdict=RelevanceVerdict.NOT_RELEVANT,
            confidence=0.8,
            rationale=" ",
        )


def test_overlong_relevance_decision_rationale_rejected() -> None:
    with pytest.raises(ValidationError):
        FactRelevanceDecision(
            fact_id="fact_001",
            verdict=RelevanceVerdict.NOT_RELEVANT,
            confidence=0.8,
            rationale="x" * (DEFAULT_MAX_RELEVANCE_RATIONALE_CHARS + 1),
        )


def test_extra_relevance_decision_field_rejected() -> None:
    with pytest.raises(ValidationError):
        FactRelevanceDecision(
            fact_id="fact_001",
            verdict=RelevanceVerdict.NOT_RELEVANT,
            confidence=0.8,
            rationale="Concise rationale.",
            source="not allowed",
        )


def test_empty_fact_input_is_valid() -> None:
    assert validate_relevance_inputs([]) == []


def test_one_fact_input_accepted() -> None:
    item = fact()

    assert validate_relevance_inputs([item]) == [item]


def test_bounded_multiple_fact_input_accepted() -> None:
    facts = [fact(fact_id=f"fact_{index}") for index in range(DEFAULT_MAX_RELEVANCE_FACTS)]

    assert validate_relevance_inputs(facts) == facts


def test_too_many_facts_rejected() -> None:
    facts = [fact(fact_id=f"fact_{index}") for index in range(DEFAULT_MAX_RELEVANCE_FACTS + 1)]

    with pytest.raises(FactRelevanceInputError, match="max_facts"):
        validate_relevance_inputs(facts)


def test_duplicate_fact_ids_rejected() -> None:
    with pytest.raises(FactRelevanceInputError, match="unique"):
        validate_relevance_inputs(
            [
                fact(fact_id="fact_duplicate"),
                fact(fact_id="fact_duplicate", claim="Different claim."),
            ]
        )


def test_fact_objects_not_mutated_by_input_validation() -> None:
    original = fact()
    before = original.model_dump(mode="json")

    validate_relevance_inputs([original])

    assert original.model_dump(mode="json") == before


def test_model_relevance_items_use_transient_keys_without_fact_ids() -> None:
    items = model_relevance_items([fact(fact_id="canonical_secret_id")])

    assert items == [
        {
            "item_key": "item_1",
            "claim": "The company charges a $99 diagnostic fee.",
            "evidence_text": "The company charges a $99 diagnostic fee.",
            "source_url": "https://example.test/source",
        }
    ]


def test_relevance_item_keys_are_stable() -> None:
    assert relevance_item_key_for_index(1) == "item_1"
    assert relevance_item_key_for_index(2) == "item_2"


def test_invalid_relevance_item_key_index_fails() -> None:
    with pytest.raises(ValueError):
        relevance_item_key_for_index(0)


def test_schema_contains_decisions_max_items() -> None:
    schema = raw_fact_relevance_response_json_schema(max_facts=3)

    assert schema["title"] == "RawFactRelevanceResponse"
    assert schema["properties"]["decisions"]["maxItems"] == 3


def test_schema_contains_rationale_max_length() -> None:
    schema = raw_fact_relevance_response_json_schema(max_rationale_chars=123)

    assert schema["$defs"]["_RawFactRelevanceItem"]["properties"]["rationale"][
        "maxLength"
    ] == 123


def test_schema_contains_confidence_bounds() -> None:
    schema = raw_fact_relevance_response_json_schema()
    confidence_schema = schema["$defs"]["_RawFactRelevanceItem"]["properties"][
        "confidence"
    ]

    assert confidence_schema["minimum"] == 0.0
    assert confidence_schema["maximum"] == 1.0


def test_schema_contains_exact_relevance_verdict_enum() -> None:
    schema = raw_fact_relevance_response_json_schema()

    assert set(schema["$defs"]["RelevanceVerdict"]["enum"]) == {
        "DIRECTLY_RELEVANT",
        "SUPPORTING_CONTEXT",
        "NOT_RELEVANT",
    }


def test_valid_raw_response_maps_to_fact_id() -> None:
    result = build_fact_relevance_decisions(
        context(),
        [fact()],
        {"decisions": [raw_decision()]},
    )[0]

    assert result.fact_id == "fact_001"
    assert result.verdict is RelevanceVerdict.DIRECTLY_RELEVANT


def test_reordered_raw_response_maps_back_in_input_order() -> None:
    facts = [
        fact(fact_id="fact_one"),
        fact(fact_id="fact_two", claim="HVAC demand increases during extreme summer heat."),
    ]

    results = build_fact_relevance_decisions(
        context(),
        facts,
        {
            "decisions": [
                raw_decision(item_key="item_2", verdict="SUPPORTING_CONTEXT"),
                raw_decision(item_key="item_1", verdict="DIRECTLY_RELEVANT"),
            ]
        },
    )

    assert [result.fact_id for result in results] == ["fact_one", "fact_two"]
    assert [result.verdict for result in results] == [
        RelevanceVerdict.DIRECTLY_RELEVANT,
        RelevanceVerdict.SUPPORTING_CONTEXT,
    ]


def test_fact_id_always_comes_from_input_object() -> None:
    result = build_fact_relevance_decisions(
        context(),
        [fact(fact_id="canonical_fact_id")],
        {"decisions": [raw_decision()]},
    )[0]

    assert result.fact_id == "canonical_fact_id"


@pytest.mark.parametrize(
    "raw_payload",
    [
        [],
        {},
        {"decisions": {}},
        {"decisions": [{"item_key": "item_1", "verdict": "DIRECTLY_RELEVANT"}]},
        {"decisions": [raw_decision(verdict="SAME_INDUSTRY")]},
        {"decisions": [raw_decision(confidence=-0.1)]},
        {"decisions": [raw_decision(rationale=" ")]},
        {"decisions": [raw_decision(rationale="x" * (DEFAULT_MAX_RELEVANCE_RATIONALE_CHARS + 1))]},
        {"decisions": [{**raw_decision(), "fact_id": "model_supplied"}]},
    ],
)
def test_malformed_raw_response_rejected(raw_payload: object) -> None:
    with pytest.raises(ValueError):
        build_fact_relevance_decisions(context(), [fact()], raw_payload)


def test_unknown_item_key_fails_response() -> None:
    with pytest.raises(ValueError, match="unknown"):
        build_fact_relevance_decisions(
            context(),
            [fact()],
            {"decisions": [raw_decision(item_key="item_99")]},
        )


def test_duplicate_item_key_fails_response() -> None:
    facts = [fact(fact_id="fact_one"), fact(fact_id="fact_two")]

    with pytest.raises(ValueError, match="duplicate"):
        build_fact_relevance_decisions(
            context(),
            facts,
            {
                "decisions": [
                    raw_decision(item_key="item_1"),
                    raw_decision(item_key="item_1", verdict="NOT_RELEVANT"),
                ]
            },
        )


def test_omitted_item_key_fails_response() -> None:
    facts = [fact(fact_id="fact_one"), fact(fact_id="fact_two")]

    with pytest.raises(ValueError, match="count"):
        build_fact_relevance_decisions(
            context(),
            facts,
            {"decisions": [raw_decision(item_key="item_1")]},
        )


def test_exact_n_for_n_completeness_required() -> None:
    with pytest.raises(ValueError, match="count"):
        build_fact_relevance_decisions(
            context(),
            [fact()],
            {
                "decisions": [
                    raw_decision(item_key="item_1"),
                    raw_decision(item_key="item_2"),
                ]
            },
        )


def test_build_decisions_does_not_mutate_fact() -> None:
    original = fact()
    before = original.model_dump(mode="json")

    build_fact_relevance_decisions(context(), [original], {"decisions": [raw_decision()]})

    assert original.model_dump(mode="json") == before


def test_evaluator_protocol_shape() -> None:
    class StaticEvaluator:
        def evaluate(
            self,
            context: ResearchRelevanceContext,
            facts: Sequence[FactEvidenceRecord],
        ) -> list[FactRelevanceDecision]:
            del context, facts
            return []

    evaluator: FactRelevanceEvaluator = StaticEvaluator()

    assert evaluator.evaluate(context(), []) == []


def test_relevance_decision_is_not_canonical_evidence_record() -> None:
    assert set(FactRelevanceDecision.model_fields) == {
        "fact_id",
        "verdict",
        "confidence",
        "rationale",
    }
    assert "classification" not in FactRelevanceDecision.model_fields
    assert "source" not in FactRelevanceDecision.model_fields
    assert "based_on" not in FactRelevanceDecision.model_fields


def test_provider_neutral_module_has_no_ollama_httpx_or_later_stage_coupling() -> None:
    source = inspect.getsource(relevance_module)

    forbidden_terms = [
        "Ollama",
        "httpx",
        "ResearchPlanExecutionResult",
        "NicheKnowledgePack",
        "sqlite3",
        "FastAPI",
        "n8n",
    ]
    for term in forbidden_terms:
        assert term not in source
