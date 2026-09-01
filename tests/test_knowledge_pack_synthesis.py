from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import inspect

from pydantic import ValidationError
import pytest

from outreach_mvp.intelligence.core_synthesis import (
    CoreFindingSection,
    CoreFindingSynthesisContext,
    CoreFindingSynthesisResult,
    CoreFindingSynthesisStatus,
)
import outreach_mvp.intelligence.knowledge_pack_synthesis as synthesis_module
from outreach_mvp.intelligence.knowledge_pack_synthesis import (
    DEFAULT_MAX_PACK_FACTS_PER_SECTION,
    MAX_PACK_FACTS_PER_SECTION_UPPER_BOUND,
    MAX_PACK_ITEMS_UPPER_BOUND,
    AreaSynthesisInput,
    KnowledgePackSynthesisIntegrityError,
    KnowledgePackSynthesisIssueKind,
    KnowledgePackSynthesisLimits,
    KnowledgePackSynthesisResponseError,
    KnowledgePackSynthesisResult,
    KnowledgePackSynthesisStatus,
    PackSynthesisContext,
    PainSignalSynthesisResult,
    SequentialKnowledgePackSynthesizer,
    SignalCategory,
    area_synthesis_input,
    build_pain_signal_result,
    build_prospect_profiles,
    build_scoring_model,
    build_service_opportunities,
    model_available_services,
    model_fact_items,
    pack_confidence,
    pain_point_id_for,
    pack_research_questions_from_plan,
    scoring_dimension_id_for,
    service_opportunity_id_for,
    signal_id_for,
)
from outreach_mvp.intelligence.relevance import RelevanceVerdict
from outreach_mvp.intelligence.research_plan import BaselineResearchPlanner, NicheResearchPlan, ResearchArea
from outreach_mvp.intelligence.research_plan_relevance import (
    QuestionFactRelevance,
    QuestionRelevanceResult,
    ResearchPlanRelevanceResult,
)
from outreach_mvp.models.evidence import EvidenceClassification, FactEvidenceRecord, SourceEvidence
from outreach_mvp.models.niche_pack import (
    CommercialRelevance,
    NicheKnowledgePack,
    ProspectProfiles,
    ScoringModel,
    ServiceTargetProfile,
    SupportedFinding,
)
from outreach_mvp.niche_intelligence.contract import NicheIntelligenceRequest


NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
GENERATED_AT = datetime(2026, 1, 2, tzinfo=timezone.utc)


def request(
    *,
    niche: str = "HVAC contractors",
    geography: str = "Ohio",
    services: list[str] | None = None,
) -> NicheIntelligenceRequest:
    return NicheIntelligenceRequest(
        niche=niche,
        geography=geography,
        available_services=services or ["AI receptionist", "Lead follow-up automation"],
    )


def plan(**kwargs) -> NicheResearchPlan:
    return BaselineResearchPlanner().plan(request(**kwargs))


def fact(
    *,
    fact_id: str,
    claim: str | None = None,
    evidence_text: str | None = None,
) -> FactEvidenceRecord:
    claim_value = claim or f"Synthetic supported claim for {fact_id}."
    return FactEvidenceRecord(
        id=fact_id,
        classification=EvidenceClassification.FACT,
        claim=claim_value,
        source=SourceEvidence(
            url=f"https://example.test/{fact_id}",
            source_type="synthetic_test_fixture",
            retrieved_at=NOW,
            evidence_text=evidence_text or claim_value,
        ),
        based_on=[],
        rationale=None,
        confidence=0.9,
    )


def assessment(
    area: ResearchArea,
    *,
    verdict: RelevanceVerdict = RelevanceVerdict.DIRECTLY_RELEVANT,
    fact_id: str | None = None,
    claim: str | None = None,
) -> QuestionFactRelevance:
    return QuestionFactRelevance(
        fact=fact(fact_id=fact_id or f"fact_{area.value.lower()}", claim=claim),
        verdict=verdict,
        confidence=0.82,
        rationale="The fact is relevant to the research question.",
        source_query_ids=[f"query_{area.value.lower()}"],
    )


def relevance_result(
    plan_value: NicheResearchPlan,
    *,
    overrides: dict[ResearchArea, list[QuestionFactRelevance]] | None = None,
    complete_overrides: dict[ResearchArea, bool] | None = None,
) -> ResearchPlanRelevanceResult:
    overrides = overrides or {}
    complete_overrides = complete_overrides or {}
    question_results: list[QuestionRelevanceResult] = []
    for question in plan_value.questions:
        assessments = overrides.get(question.area, [assessment(question.area)])
        question_results.append(
            QuestionRelevanceResult(
                area=question.area,
                question_id=question.question_id,
                question=question.question,
                complete=complete_overrides.get(question.area, True),
                assessments=assessments,
            )
        )
    facts_evaluated = sum(len(result.assessments) for result in question_results)
    return ResearchPlanRelevanceResult(
        plan_id=plan_value.plan_id,
        niche=plan_value.niche,
        geography=plan_value.geography,
        questions_available=len(plan_value.questions),
        questions_with_facts=len(question_results),
        questions_evaluated=sum(1 for result in question_results if result.complete),
        facts_evaluated=facts_evaluated,
        directly_relevant_count=sum(
            1
            for result in question_results
            for item in result.assessments
            if item.verdict is RelevanceVerdict.DIRECTLY_RELEVANT
        ),
        supporting_context_count=sum(
            1
            for result in question_results
            for item in result.assessments
            if item.verdict is RelevanceVerdict.SUPPORTING_CONTEXT
        ),
        not_relevant_count=sum(
            1
            for result in question_results
            for item in result.assessments
            if item.verdict is RelevanceVerdict.NOT_RELEVANT
        ),
        question_results=question_results,
        issues=[],
    )


def input_for(plan_value: NicheResearchPlan, relevance: ResearchPlanRelevanceResult, area: ResearchArea) -> AreaSynthesisInput:
    result = next(item for item in relevance.question_results if item.area is area)
    return area_synthesis_input(result)


def raw_pain_signal_payload() -> dict:
    return {
        "pain_points": [
            {
                "name": "Missed inquiries",
                "description": "Evidence indicates missed inquiries can matter commercially.",
                "commercial_relevance": "HIGH",
                "supporting_fact_keys": ["fact_1"],
                "confidence": 0.81,
            }
        ],
        "buying_signals": [
            {
                "name": "Emergency service promoted",
                "description": "The business advertises urgent services.",
                "supporting_fact_keys": ["fact_1"],
                "confidence": 0.8,
            }
        ],
        "negative_signals": [
            {
                "name": "Inactive profile risk",
                "description": "Evidence can indicate weak current activity.",
                "supporting_fact_keys": ["fact_1"],
                "confidence": 0.78,
            }
        ],
        "timing_signals": [
            {
                "name": "Seasonal demand approaching",
                "description": "Evidence can indicate time-sensitive demand.",
                "supporting_fact_keys": ["fact_1"],
                "confidence": 0.79,
            }
        ],
    }


def raw_service_payload() -> dict:
    return {
        "service_opportunities": [
            {
                "service_key": "service_1",
                "problem_keys": ["pain_1"],
                "target_profiles": ["healthy_high_value", "healthy_mid_value"],
                "rationale": "The available service addresses the evidenced pain.",
                "supporting_fact_keys": ["fact_1"],
                "confidence": 0.77,
            },
            {
                "service_key": "service_2",
                "problem_keys": ["pain_1"],
                "target_profiles": ["struggling_viable"],
                "rationale": "The available service can be narrowed for viable struggling firms.",
                "supporting_fact_keys": ["fact_1"],
                "confidence": 0.74,
            },
        ]
    }


def raw_profiles_payload() -> dict:
    return {
        "healthy_high_value": {
            "description": "Healthy high-value prospects show strong opportunity and buying signals.",
            "qualifying_signal_keys": ["buying_signal_1", "timing_signal_1"],
            "disqualifying_signal_keys": [],
            "recommended_service_opportunity_keys": ["opportunity_1"],
            "supporting_fact_keys": ["fact_1"],
            "confidence": 0.76,
        },
        "healthy_mid_value": {
            "description": "Healthy mid-value prospects show moderate opportunity and current activity.",
            "qualifying_signal_keys": ["buying_signal_1"],
            "disqualifying_signal_keys": [],
            "recommended_service_opportunity_keys": ["opportunity_1"],
            "supporting_fact_keys": ["fact_1"],
            "confidence": 0.75,
        },
        "struggling_viable": {
            "description": "Struggling viable prospects show problems while retaining signs of activity.",
            "qualifying_signal_keys": ["timing_signal_1"],
            "disqualifying_signal_keys": ["negative_signal_1"],
            "recommended_service_opportunity_keys": ["opportunity_2"],
            "supporting_fact_keys": ["fact_1"],
            "confidence": 0.73,
        },
        "reject": {
            "description": "Reject prospects show inactive or poor-fit conditions.",
            "qualifying_signal_keys": ["negative_signal_1"],
            "disqualifying_signal_keys": [],
            "recommended_service_opportunity_keys": [],
            "supporting_fact_keys": ["fact_2"],
            "confidence": 0.72,
        },
    }


def raw_scoring_payload() -> dict:
    return {
        "dimensions": [
            {
                "name": "Pain intensity",
                "description": "Measures evidenced severity of the problem.",
                "weight": 40,
                "supporting_fact_keys": ["fact_1"],
                "confidence": 0.76,
            },
            {
                "name": "Service fit",
                "description": "Measures evidence that available services address the problem.",
                "weight": 35,
                "supporting_fact_keys": ["fact_1"],
                "confidence": 0.75,
            },
            {
                "name": "Timing",
                "description": "Measures urgency from observed timing signals.",
                "weight": 25,
                "supporting_fact_keys": ["fact_1"],
                "confidence": 0.74,
            },
        ]
    }


def raw_scoring_payload_with_weights(weights: list[float]) -> dict:
    payload = raw_scoring_payload()
    base_dimensions = payload["dimensions"]
    dimensions = []
    for index, weight in enumerate(weights, start=1):
        dimension = deepcopy(base_dimensions[(index - 1) % len(base_dimensions)])
        dimension["name"] = f"Scoring dimension {index}"
        dimension["description"] = f"Measures criterion {index} from direct evidence."
        dimension["weight"] = weight
        dimensions.append(dimension)
    payload["dimensions"] = dimensions
    return payload


class StaticCoreSynthesizer:
    def __init__(self) -> None:
        self.calls: list[CoreFindingSynthesisContext] = []

    def synthesize(
        self,
        context: CoreFindingSynthesisContext,
        assessments: list[QuestionFactRelevance],
    ) -> CoreFindingSynthesisResult:
        self.calls.append(context)
        direct = next(item for item in assessments if item.verdict is RelevanceVerdict.DIRECTLY_RELEVANT)
        return CoreFindingSynthesisResult(
            section=context.section,
            area=context.area,
            question_id=context.question_id,
            research_complete=context.research_complete,
            status=CoreFindingSynthesisStatus.SYNTHESIZED,
            findings=[
                SupportedFinding(
                    id=f"core_{context.section.value.lower()}",
                    statement=f"{context.section.value} supported finding.",
                    evidence_ids=[direct.fact.id],
                    confidence=0.8,
                )
            ],
            eligible_direct_fact_ids=[direct.fact.id],
            supporting_context_fact_ids=[
                item.fact.id for item in assessments if item.verdict is RelevanceVerdict.SUPPORTING_CONTEXT
            ],
        )


class StaticHeterogeneousSynthesizer:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def synthesize_pains_and_signals(
        self,
        *,
        context: PackSynthesisContext,
        pain_points: AreaSynthesisInput,
        buying_signals: AreaSynthesisInput,
        negative_signals: AreaSynthesisInput,
        timing_signals: AreaSynthesisInput,
    ) -> PainSignalSynthesisResult:
        del context
        self.calls.append("pains_signals")
        return build_pain_signal_result(
            pain_points=pain_points,
            buying_signals=buying_signals,
            negative_signals=negative_signals,
            timing_signals=timing_signals,
            raw_payload=raw_pain_signal_payload(),
        )

    def synthesize_service_opportunities(
        self,
        *,
        context: PackSynthesisContext,
        service_opportunities: AreaSynthesisInput,
        pain_points: list,
    ) -> list:
        self.calls.append("service_opportunities")
        return build_service_opportunities(
            context=context,
            service_opportunities=service_opportunities,
            pain_points=pain_points,
            raw_payload=raw_service_payload(),
        )

    def synthesize_prospect_profiles(
        self,
        *,
        context: PackSynthesisContext,
        prospect_profiles: AreaSynthesisInput,
        rejection_criteria: AreaSynthesisInput,
        buying_signals: list,
        negative_signals: list,
        timing_signals: list,
        service_opportunities: list,
    ) -> ProspectProfiles:
        del context
        self.calls.append("prospect_profiles")
        return build_prospect_profiles(
            prospect_profiles=prospect_profiles,
            rejection_criteria=rejection_criteria,
            buying_signals=buying_signals,
            negative_signals=negative_signals,
            timing_signals=timing_signals,
            service_opportunities=service_opportunities,
            raw_payload=raw_profiles_payload(),
        )

    def synthesize_scoring_model(
        self,
        *,
        context: PackSynthesisContext,
        scoring_inputs: AreaSynthesisInput,
    ) -> ScoringModel:
        del context
        self.calls.append("scoring")
        return build_scoring_model(scoring_inputs=scoring_inputs, raw_payload=raw_scoring_payload())


class EmptyPainPointSynthesizer(StaticHeterogeneousSynthesizer):
    def __init__(self, *, keep_signals: bool = False) -> None:
        super().__init__()
        self._keep_signals = keep_signals

    def synthesize_pains_and_signals(
        self,
        *,
        context: PackSynthesisContext,
        pain_points: AreaSynthesisInput,
        buying_signals: AreaSynthesisInput,
        negative_signals: AreaSynthesisInput,
        timing_signals: AreaSynthesisInput,
    ) -> PainSignalSynthesisResult:
        del context
        self.calls.append("pains_signals")
        payload = raw_pain_signal_payload()
        payload["pain_points"] = []
        if not self._keep_signals:
            payload["buying_signals"] = []
            payload["negative_signals"] = []
            payload["timing_signals"] = []
        return build_pain_signal_result(
            pain_points=pain_points,
            buying_signals=buying_signals,
            negative_signals=negative_signals,
            timing_signals=timing_signals,
            raw_payload=payload,
        )


class EmptyServiceOpportunitySynthesizer(StaticHeterogeneousSynthesizer):
    def synthesize_service_opportunities(
        self,
        *,
        context: PackSynthesisContext,
        service_opportunities: AreaSynthesisInput,
        pain_points: list,
    ) -> list:
        self.calls.append("service_opportunities")
        return build_service_opportunities(
            context=context,
            service_opportunities=service_opportunities,
            pain_points=pain_points,
            raw_payload={"service_opportunities": []},
        )


def synthesizer(core=None, heterogeneous=None) -> SequentialKnowledgePackSynthesizer:
    return SequentialKnowledgePackSynthesizer(
        core_synthesizer=core or StaticCoreSynthesizer(),
        heterogeneous_synthesizer=heterogeneous or StaticHeterogeneousSynthesizer(),
        clock=lambda: GENERATED_AT,
    )


def test_plan_relevance_identity_mismatch_is_fatal() -> None:
    plan_value = plan()
    relevance = relevance_result(plan_value).model_copy(update={"plan_id": "other"})

    with pytest.raises(KnowledgePackSynthesisIntegrityError):
        synthesizer().synthesize(plan_value, relevance)


def test_question_area_or_text_mismatch_is_fatal() -> None:
    plan_value = plan()
    relevance = relevance_result(plan_value)
    first = relevance.question_results[0]
    relevance.question_results[0] = first.model_copy(update={"area": ResearchArea.ECONOMICS})

    with pytest.raises(KnowledgePackSynthesisIntegrityError):
        synthesizer().synthesize(plan_value, relevance)


def test_incomplete_relevance_yields_no_pack() -> None:
    plan_value = plan()
    relevance = relevance_result(
        plan_value,
        complete_overrides={ResearchArea.PAIN_POINTS: False},
    )

    result = synthesizer().synthesize(plan_value, relevance)

    assert result.status is KnowledgePackSynthesisStatus.INCOMPLETE_RESEARCH
    assert result.pack is None
    assert result.incomplete_areas == [ResearchArea.PAIN_POINTS]


def test_insufficient_required_direct_evidence_yields_no_pack() -> None:
    plan_value = plan()
    relevance = relevance_result(
        plan_value,
        overrides={
            ResearchArea.PAIN_POINTS: [
                assessment(ResearchArea.PAIN_POINTS, verdict=RelevanceVerdict.SUPPORTING_CONTEXT)
            ]
        },
    )

    result = synthesizer().synthesize(plan_value, relevance)

    assert result.status is KnowledgePackSynthesisStatus.INSUFFICIENT_EVIDENCE
    assert result.pack is None
    assert result.insufficient_evidence_areas == [ResearchArea.PAIN_POINTS]


def test_complete_sufficient_synthesis_constructs_valid_niche_knowledge_pack() -> None:
    plan_value = plan()
    result = synthesizer().synthesize(plan_value, relevance_result(plan_value))

    assert result.status is KnowledgePackSynthesisStatus.COMPLETE
    assert isinstance(result.pack, NicheKnowledgePack)
    assert result.pack.niche == "HVAC contractors"
    assert result.pack.prospect_profiles.struggling_viable.description
    assert result.pack.generated_at == GENERATED_AT


def test_core_sections_use_existing_core_synthesizer_in_expected_order() -> None:
    core = StaticCoreSynthesizer()
    hetero = StaticHeterogeneousSynthesizer()
    plan_value = plan()

    synthesizer(core=core, heterogeneous=hetero).synthesize(plan_value, relevance_result(plan_value))

    assert [call.section for call in core.calls] == [
        CoreFindingSection.BUSINESS_MODEL,
        CoreFindingSection.INDUSTRY_ECONOMICS,
        CoreFindingSection.CUSTOMER_ACQUISITION,
    ]
    assert hetero.calls == ["pains_signals", "service_opportunities", "prospect_profiles", "scoring"]


def test_empty_synthesized_pain_points_are_insufficient_without_dependent_calls() -> None:
    hetero = EmptyPainPointSynthesizer()
    plan_value = plan()

    result = synthesizer(heterogeneous=hetero).synthesize(plan_value, relevance_result(plan_value))

    assert result.status is KnowledgePackSynthesisStatus.INSUFFICIENT_EVIDENCE
    assert result.pack is None
    assert result.insufficient_evidence_areas == [ResearchArea.PAIN_POINTS]
    assert result.issues[0].kind is KnowledgePackSynthesisIssueKind.INSUFFICIENT_EVIDENCE
    assert result.issues[0].message == "Required evidence-backed content was not available for Knowledge Pack assembly."
    assert hetero.calls == ["pains_signals"]


def test_signals_do_not_allow_service_synthesis_without_pain_points() -> None:
    hetero = EmptyPainPointSynthesizer(keep_signals=True)
    plan_value = plan()

    result = synthesizer(heterogeneous=hetero).synthesize(plan_value, relevance_result(plan_value))

    assert result.status is KnowledgePackSynthesisStatus.INSUFFICIENT_EVIDENCE
    assert result.status is not KnowledgePackSynthesisStatus.SYNTHESIS_FAILED
    assert result.pack is None
    assert hetero.calls == ["pains_signals"]


def test_pain_points_present_allow_service_synthesis_to_proceed() -> None:
    hetero = StaticHeterogeneousSynthesizer()
    plan_value = plan()

    result = synthesizer(heterogeneous=hetero).synthesize(plan_value, relevance_result(plan_value))

    assert result.status is KnowledgePackSynthesisStatus.COMPLETE
    assert "service_opportunities" in hetero.calls


def test_empty_service_opportunities_are_insufficient_before_profiles_or_scoring() -> None:
    hetero = EmptyServiceOpportunitySynthesizer()
    plan_value = plan()

    result = synthesizer(heterogeneous=hetero).synthesize(plan_value, relevance_result(plan_value))

    assert result.status is KnowledgePackSynthesisStatus.INSUFFICIENT_EVIDENCE
    assert result.pack is None
    assert result.insufficient_evidence_areas == [ResearchArea.SERVICE_OPPORTUNITIES]
    assert result.issues[0].kind is KnowledgePackSynthesisIssueKind.INSUFFICIENT_EVIDENCE
    assert result.issues[0].message == "Required evidence-backed content was not available for Knowledge Pack assembly."
    assert hetero.calls == ["pains_signals", "service_opportunities"]


def test_no_direct_scoring_evidence_is_insufficient_before_scoring_call() -> None:
    core = StaticCoreSynthesizer()
    hetero = StaticHeterogeneousSynthesizer()
    plan_value = plan()
    relevance = relevance_result(
        plan_value,
        overrides={
            ResearchArea.SCORING_INPUTS: [
                assessment(ResearchArea.SCORING_INPUTS, verdict=RelevanceVerdict.SUPPORTING_CONTEXT)
            ]
        },
    )

    result = synthesizer(core=core, heterogeneous=hetero).synthesize(plan_value, relevance)

    assert result.status is KnowledgePackSynthesisStatus.INSUFFICIENT_EVIDENCE
    assert result.pack is None
    assert result.insufficient_evidence_areas == [ResearchArea.SCORING_INPUTS]
    assert core.calls == []
    assert hetero.calls == []


def test_not_relevant_is_excluded_from_model_fact_items() -> None:
    plan_value = plan()
    relevance = relevance_result(
        plan_value,
        overrides={
            ResearchArea.PAIN_POINTS: [
                assessment(ResearchArea.PAIN_POINTS),
                assessment(
                    ResearchArea.PAIN_POINTS,
                    fact_id="irrelevant_fact",
                    verdict=RelevanceVerdict.NOT_RELEVANT,
                    claim="Customer Service Rep AI answers calls and books jobs 24/7.",
                ),
            ]
        },
    )
    area_input = input_for(plan_value, relevance, ResearchArea.PAIN_POINTS)

    items = model_fact_items(area_input)

    assert len(items) == 1
    assert "irrelevant_fact" not in str(items)
    assert "Customer Service Rep AI" not in str(items)


def test_supporting_only_cannot_produce_pack_item() -> None:
    plan_value = plan()
    relevance = relevance_result(
        plan_value,
        overrides={
            ResearchArea.PAIN_POINTS: [
                assessment(ResearchArea.PAIN_POINTS, fact_id="support", verdict=RelevanceVerdict.SUPPORTING_CONTEXT),
                assessment(ResearchArea.PAIN_POINTS, fact_id="direct", verdict=RelevanceVerdict.DIRECTLY_RELEVANT),
            ]
        },
    )
    area_input = input_for(plan_value, relevance, ResearchArea.PAIN_POINTS)
    payload = raw_pain_signal_payload()
    payload["pain_points"][0]["supporting_fact_keys"] = ["fact_1"]

    with pytest.raises(KnowledgePackSynthesisResponseError):
        build_pain_signal_result(
            pain_points=area_input,
            buying_signals=input_for(plan_value, relevance, ResearchArea.BUYING_SIGNALS),
            negative_signals=input_for(plan_value, relevance, ResearchArea.NEGATIVE_SIGNALS),
            timing_signals=input_for(plan_value, relevance, ResearchArea.TIMING_SIGNALS),
            raw_payload=payload,
        )


def test_pain_signal_generation_uses_canonical_fact_ids_and_global_signal_ids() -> None:
    plan_value = plan()
    relevance = relevance_result(plan_value)
    result = build_pain_signal_result(
        pain_points=input_for(plan_value, relevance, ResearchArea.PAIN_POINTS),
        buying_signals=input_for(plan_value, relevance, ResearchArea.BUYING_SIGNALS),
        negative_signals=input_for(plan_value, relevance, ResearchArea.NEGATIVE_SIGNALS),
        timing_signals=input_for(plan_value, relevance, ResearchArea.TIMING_SIGNALS),
        raw_payload=raw_pain_signal_payload(),
    )

    assert result.pain_points[0].evidence_ids == ["fact_pain_points"]
    assert result.pain_points[0].commercial_relevance is CommercialRelevance.HIGH
    signal_ids = {
        result.buying_signals[0].id,
        result.negative_signals[0].id,
        result.timing_signals[0].id,
    }
    assert len(signal_ids) == 3


def test_unknown_transient_fact_key_rejected() -> None:
    plan_value = plan()
    relevance = relevance_result(plan_value)
    payload = raw_pain_signal_payload()
    payload["pain_points"][0]["supporting_fact_keys"] = ["fact_999"]

    with pytest.raises(KnowledgePackSynthesisResponseError):
        build_pain_signal_result(
            pain_points=input_for(plan_value, relevance, ResearchArea.PAIN_POINTS),
            buying_signals=input_for(plan_value, relevance, ResearchArea.BUYING_SIGNALS),
            negative_signals=input_for(plan_value, relevance, ResearchArea.NEGATIVE_SIGNALS),
            timing_signals=input_for(plan_value, relevance, ResearchArea.TIMING_SIGNALS),
            raw_payload=payload,
        )


def test_duplicate_fact_identity_conflict_is_fatal_across_final_source_evidence() -> None:
    plan_value = plan()
    relevance = relevance_result(
        plan_value,
        overrides={
            ResearchArea.PAIN_POINTS: [assessment(ResearchArea.PAIN_POINTS, fact_id="shared", claim="First claim.")],
            ResearchArea.BUYING_SIGNALS: [assessment(ResearchArea.BUYING_SIGNALS, fact_id="shared", claim="Second claim.")],
        },
    )

    with pytest.raises(KnowledgePackSynthesisIntegrityError):
        synthesizer().synthesize(plan_value, relevance)


def test_deterministic_pain_signal_service_and_scoring_ids() -> None:
    pain_id = pain_point_id_for(name="Missed inquiries", description="Evidence indicates missed inquiries can matter commercially.", evidence_ids=["fact_pain_points"])
    signal_id = signal_id_for(category=SignalCategory.BUYING, name="Emergency service promoted", description="The business advertises urgent services.", evidence_ids=["fact_buying_signals"])
    service_id = service_opportunity_id_for(
        service_name="AI receptionist",
        problem_ids=[pain_id],
        target_profiles=["healthy_high_value"],
        rationale="The available service addresses the evidenced pain.",
        evidence_ids=["fact_service_opportunities"],
    )
    scoring_id = scoring_dimension_id_for(name="Pain intensity", description="Measures evidenced severity of the problem.", evidence_ids=["fact_scoring_inputs"])

    assert pain_id.startswith("pain_")
    assert signal_id.startswith("signal_")
    assert service_id.startswith("service_opportunity_")
    assert scoring_id.startswith("scoring_dimension_")
    assert pain_id == pain_point_id_for(name=" missed   INQUIRIES ", description=" evidence indicates missed inquiries can matter commercially. ", evidence_ids=["fact_pain_points"])


def test_available_service_transient_keys_and_enforcement() -> None:
    context = PackSynthesisContext(
        plan_id="plan_1",
        niche="HVAC contractors",
        geography="Ohio",
        available_services=["AI Receptionist", "Lead follow-up automation"],
    )
    assert model_available_services(context) == [
        {"service_key": "service_1", "service_name": "AI Receptionist"},
        {"service_key": "service_2", "service_name": "Lead follow-up automation"},
    ]


def test_unknown_service_key_rejected() -> None:
    plan_value = plan()
    relevance = relevance_result(plan_value)
    pain_signal = StaticHeterogeneousSynthesizer().synthesize_pains_and_signals(
        context=PackSynthesisContext(plan_id=plan_value.plan_id, niche=plan_value.niche, geography=plan_value.geography, available_services=plan_value.available_services),
        pain_points=input_for(plan_value, relevance, ResearchArea.PAIN_POINTS),
        buying_signals=input_for(plan_value, relevance, ResearchArea.BUYING_SIGNALS),
        negative_signals=input_for(plan_value, relevance, ResearchArea.NEGATIVE_SIGNALS),
        timing_signals=input_for(plan_value, relevance, ResearchArea.TIMING_SIGNALS),
    )
    payload = raw_service_payload()
    payload["service_opportunities"][0]["service_key"] = "service_999"

    with pytest.raises(KnowledgePackSynthesisResponseError):
        build_service_opportunities(
            context=PackSynthesisContext(plan_id=plan_value.plan_id, niche=plan_value.niche, geography=plan_value.geography, available_services=plan_value.available_services),
            service_opportunities=input_for(plan_value, relevance, ResearchArea.SERVICE_OPPORTUNITIES),
            pain_points=pain_signal.pain_points,
            raw_payload=payload,
        )


def test_reject_cannot_be_service_target() -> None:
    plan_value = plan()
    relevance = relevance_result(plan_value)
    pain_signal = StaticHeterogeneousSynthesizer().synthesize_pains_and_signals(
        context=PackSynthesisContext(plan_id=plan_value.plan_id, niche=plan_value.niche, geography=plan_value.geography, available_services=plan_value.available_services),
        pain_points=input_for(plan_value, relevance, ResearchArea.PAIN_POINTS),
        buying_signals=input_for(plan_value, relevance, ResearchArea.BUYING_SIGNALS),
        negative_signals=input_for(plan_value, relevance, ResearchArea.NEGATIVE_SIGNALS),
        timing_signals=input_for(plan_value, relevance, ResearchArea.TIMING_SIGNALS),
    )
    payload = raw_service_payload()
    payload["service_opportunities"][0]["target_profiles"] = ["reject"]

    with pytest.raises(KnowledgePackSynthesisResponseError):
        build_service_opportunities(
            context=PackSynthesisContext(plan_id=plan_value.plan_id, niche=plan_value.niche, geography=plan_value.geography, available_services=plan_value.available_services),
            service_opportunities=input_for(plan_value, relevance, ResearchArea.SERVICE_OPPORTUNITIES),
            pain_points=pain_signal.pain_points,
            raw_payload=payload,
        )


def test_profile_signal_and_opportunity_refs_resolve_and_four_profiles_required() -> None:
    plan_value = plan()
    relevance = relevance_result(plan_value)
    hetero = StaticHeterogeneousSynthesizer()
    context_value = PackSynthesisContext(plan_id=plan_value.plan_id, niche=plan_value.niche, geography=plan_value.geography, available_services=plan_value.available_services)
    pain_signal = hetero.synthesize_pains_and_signals(
        context=context_value,
        pain_points=input_for(plan_value, relevance, ResearchArea.PAIN_POINTS),
        buying_signals=input_for(plan_value, relevance, ResearchArea.BUYING_SIGNALS),
        negative_signals=input_for(plan_value, relevance, ResearchArea.NEGATIVE_SIGNALS),
        timing_signals=input_for(plan_value, relevance, ResearchArea.TIMING_SIGNALS),
    )
    opportunities = hetero.synthesize_service_opportunities(
        context=context_value,
        service_opportunities=input_for(plan_value, relevance, ResearchArea.SERVICE_OPPORTUNITIES),
        pain_points=pain_signal.pain_points,
    )

    profiles = build_prospect_profiles(
        prospect_profiles=input_for(plan_value, relevance, ResearchArea.PROSPECT_PROFILES),
        rejection_criteria=input_for(plan_value, relevance, ResearchArea.REJECTION_CRITERIA),
        buying_signals=pain_signal.buying_signals,
        negative_signals=pain_signal.negative_signals,
        timing_signals=pain_signal.timing_signals,
        service_opportunities=opportunities,
        raw_payload=raw_profiles_payload(),
    )

    assert profiles.healthy_high_value.recommended_service_opportunity_ids
    assert profiles.healthy_mid_value.description
    assert profiles.struggling_viable.recommended_service_opportunity_ids == [opportunities[1].id]
    assert profiles.reject.recommended_service_opportunity_ids == []


def test_missing_profile_or_unknown_profile_refs_fail() -> None:
    plan_value = plan()
    relevance = relevance_result(plan_value)
    hetero = StaticHeterogeneousSynthesizer()
    context_value = PackSynthesisContext(plan_id=plan_value.plan_id, niche=plan_value.niche, geography=plan_value.geography, available_services=plan_value.available_services)
    pain_signal = hetero.synthesize_pains_and_signals(
        context=context_value,
        pain_points=input_for(plan_value, relevance, ResearchArea.PAIN_POINTS),
        buying_signals=input_for(plan_value, relevance, ResearchArea.BUYING_SIGNALS),
        negative_signals=input_for(plan_value, relevance, ResearchArea.NEGATIVE_SIGNALS),
        timing_signals=input_for(plan_value, relevance, ResearchArea.TIMING_SIGNALS),
    )
    opportunities = hetero.synthesize_service_opportunities(
        context=context_value,
        service_opportunities=input_for(plan_value, relevance, ResearchArea.SERVICE_OPPORTUNITIES),
        pain_points=pain_signal.pain_points,
    )
    missing = deepcopy(raw_profiles_payload())
    del missing["struggling_viable"]
    with pytest.raises(KnowledgePackSynthesisResponseError):
        build_prospect_profiles(
            prospect_profiles=input_for(plan_value, relevance, ResearchArea.PROSPECT_PROFILES),
            rejection_criteria=input_for(plan_value, relevance, ResearchArea.REJECTION_CRITERIA),
            buying_signals=pain_signal.buying_signals,
            negative_signals=pain_signal.negative_signals,
            timing_signals=pain_signal.timing_signals,
            service_opportunities=opportunities,
            raw_payload=missing,
        )


def test_scoring_weights_are_normalized_to_100_and_dimensions_are_evidence_backed() -> None:
    plan_value = plan()
    relevance = relevance_result(plan_value)
    scoring = build_scoring_model(
        scoring_inputs=input_for(plan_value, relevance, ResearchArea.SCORING_INPUTS),
        raw_payload=raw_scoring_payload(),
    )

    assert sum(dimension.weight for dimension in scoring.dimensions) == 100
    assert scoring.dimensions[0].evidence_ids == ["fact_scoring_inputs"]


@pytest.mark.parametrize(
    ("raw_weights", "expected_weights"),
    [
        ([0.92, 0.92, 0.92, 0.92], [25.0, 25.0, 25.0, 25.0]),
        ([40, 30, 20, 10], [40.0, 30.0, 20.0, 10.0]),
        ([4, 3, 2, 1], [40.0, 30.0, 20.0, 10.0]),
        ([1, 1, 1], [33.333333, 33.333333, 33.333334]),
        ([1.5, 2.5, 6.0], [15.0, 25.0, 60.0]),
        ([0.92], [100.0]),
    ],
)
def test_scoring_weight_normalization_cases(raw_weights: list[float], expected_weights: list[float]) -> None:
    plan_value = plan()
    relevance = relevance_result(plan_value)
    scoring = build_scoring_model(
        scoring_inputs=input_for(plan_value, relevance, ResearchArea.SCORING_INPUTS),
        raw_payload=raw_scoring_payload_with_weights(raw_weights),
    )

    assert [dimension.weight for dimension in scoring.dimensions] == expected_weights
    assert sum(dimension.weight for dimension in scoring.dimensions) == pytest.approx(100.0)
    assert isinstance(scoring, ScoringModel)


def test_scoring_weight_normalization_is_deterministic_and_preserves_order_and_content() -> None:
    plan_value = plan()
    relevance = relevance_result(plan_value)
    scoring_input = input_for(plan_value, relevance, ResearchArea.SCORING_INPUTS)
    raw_payload = raw_scoring_payload_with_weights([0.92, 0.92, 0.92, 0.92])

    first = build_scoring_model(scoring_inputs=scoring_input, raw_payload=deepcopy(raw_payload))
    second = build_scoring_model(scoring_inputs=scoring_input, raw_payload=deepcopy(raw_payload))

    assert [dimension.weight for dimension in first.dimensions] == [25.0, 25.0, 25.0, 25.0]
    assert [dimension.weight for dimension in first.dimensions] == [dimension.weight for dimension in second.dimensions]
    assert [dimension.name for dimension in first.dimensions] == [
        "Scoring dimension 1",
        "Scoring dimension 2",
        "Scoring dimension 3",
        "Scoring dimension 4",
    ]
    assert [dimension.description for dimension in first.dimensions] == [
        "Measures criterion 1 from direct evidence.",
        "Measures criterion 2 from direct evidence.",
        "Measures criterion 3 from direct evidence.",
        "Measures criterion 4 from direct evidence.",
    ]
    assert [dimension.confidence for dimension in first.dimensions] == [0.76, 0.75, 0.74, 0.76]
    assert [dimension.evidence_ids for dimension in first.dimensions] == [["fact_scoring_inputs"]] * 4
    assert [dimension.id for dimension in first.dimensions] == [dimension.id for dimension in second.dimensions]


@pytest.mark.parametrize("weights", [[0], [-1], [float("nan")], [float("inf")], [0.000000001, 100.0]])
def test_scoring_weight_normalization_rejects_invalid_values_without_clipping(weights: list[float]) -> None:
    with pytest.raises(KnowledgePackSynthesisResponseError):
        synthesis_module._normalize_scoring_weights(weights)


def test_scoring_weight_normalization_keeps_fact_key_and_direct_evidence_validation_first() -> None:
    plan_value = plan()
    relevance = relevance_result(plan_value)
    payload = raw_scoring_payload()
    payload["dimensions"][0]["supporting_fact_keys"] = ["fact_999"]

    with pytest.raises(KnowledgePackSynthesisResponseError):
        build_scoring_model(
            scoring_inputs=input_for(plan_value, relevance, ResearchArea.SCORING_INPUTS),
            raw_payload=payload,
        )

    supporting_only = relevance_result(
        plan_value,
        overrides={
            ResearchArea.SCORING_INPUTS: [
                assessment(ResearchArea.SCORING_INPUTS, verdict=RelevanceVerdict.SUPPORTING_CONTEXT)
            ]
        },
    )
    with pytest.raises(KnowledgePackSynthesisResponseError):
        build_scoring_model(
            scoring_inputs=input_for(plan_value, supporting_only, ResearchArea.SCORING_INPUTS),
            raw_payload=raw_scoring_payload(),
        )


def test_research_questions_are_deterministic_from_plan_without_model_call() -> None:
    plan_value = plan()
    questions = pack_research_questions_from_plan(plan_value)

    assert [question.id for question in questions] == [question.question_id for question in plan_value.questions]
    assert [question.question for question in questions] == [question.question for question in plan_value.questions]
    assert all(question.priority.value == "HIGH" for question in questions)


def test_source_evidence_contains_cited_canonical_facts_only_and_deduped() -> None:
    plan_value = plan()
    shared = assessment(ResearchArea.PAIN_POINTS, fact_id="shared_fact")
    relevance = relevance_result(
        plan_value,
        overrides={
            ResearchArea.PAIN_POINTS: [shared],
            ResearchArea.BUYING_SIGNALS: [assessment(ResearchArea.BUYING_SIGNALS, fact_id="shared_fact")],
        },
    )
    result = synthesizer().synthesize(plan_value, relevance)

    assert result.pack is not None
    ids = [record.id for record in result.pack.source_evidence]
    assert len(ids) == len(set(ids))
    assert all(isinstance(record, FactEvidenceRecord) for record in result.pack.source_evidence)


def test_pack_confidence_is_deterministic_average_times_coverage() -> None:
    plan_value = plan()
    result = synthesizer().synthesize(plan_value, relevance_result(plan_value))

    assert result.pack is not None
    recomputed = pack_confidence(
        business_model=result.pack.business_model,
        industry_economics=result.pack.industry_economics,
        customer_acquisition=result.pack.customer_acquisition,
        common_pain_points=result.pack.common_pain_points,
        buying_signals=result.pack.buying_signals,
        negative_signals=result.pack.negative_signals,
        timing_signals=result.pack.timing_signals,
        prospect_profiles=result.pack.prospect_profiles,
        service_opportunities=result.pack.service_opportunities,
        scoring_model=result.pack.scoring_model,
        section_coverage=1.0,
    )

    assert result.pack.confidence == recomputed


def test_canonical_fact_and_plan_and_relevance_objects_are_not_mutated() -> None:
    plan_value = plan()
    relevance = relevance_result(plan_value)
    plan_before = plan_value.model_dump(mode="json")
    relevance_before = relevance.model_dump(mode="json")
    fact_before = relevance.question_results[0].assessments[0].fact.model_dump(mode="json")

    synthesizer().synthesize(plan_value, relevance)

    assert plan_value.model_dump(mode="json") == plan_before
    assert relevance.model_dump(mode="json") == relevance_before
    assert relevance.question_results[0].assessments[0].fact.model_dump(mode="json") == fact_before


def test_heterogeneous_synthesis_failure_returns_synthesis_failed_without_pack() -> None:
    class FailingHetero(StaticHeterogeneousSynthesizer):
        def synthesize_pains_and_signals(self, **kwargs):
            raise KnowledgePackSynthesisResponseError("raw provider payload should stay hidden")

    plan_value = plan()
    result = synthesizer(heterogeneous=FailingHetero()).synthesize(plan_value, relevance_result(plan_value))

    assert result.status is KnowledgePackSynthesisStatus.SYNTHESIS_FAILED
    assert result.pack is None
    assert "raw provider payload" not in result.issues[0].message


@pytest.mark.parametrize(
    ("niche", "geography", "services"),
    [
        ("HVAC contractors", "Ohio", ["AI receptionist", "Lead follow-up automation"]),
        ("Dental clinics", "Florida", ["Appointment follow-up", "Website conversion cleanup"]),
        ("Banquet halls", "Texas", ["Event inquiry automation", "Review workflow"]),
    ],
)
def test_three_niche_portability_without_production_branches(
    niche: str,
    geography: str,
    services: list[str],
) -> None:
    plan_value = plan(niche=niche, geography=geography, services=services)
    result = synthesizer().synthesize(plan_value, relevance_result(plan_value))

    assert result.status is KnowledgePackSynthesisStatus.COMPLETE
    assert result.pack is not None
    assert result.pack.niche == niche
    assert result.pack.geography == geography
    assert result.pack.available_services == [service.lower() for service in services]


def test_result_contract_rejects_inconsistent_pack_status() -> None:
    with pytest.raises(ValidationError):
        KnowledgePackSynthesisResult(
            plan_id="plan_1",
            niche="HVAC contractors",
            geography="Ohio",
            status=KnowledgePackSynthesisStatus.COMPLETE,
            pack=None,
        )


def test_limits_contract_bounds_and_defaults() -> None:
    limits = KnowledgePackSynthesisLimits()

    assert limits.max_facts_per_section == DEFAULT_MAX_PACK_FACTS_PER_SECTION
    assert limits.max_facts_per_section <= MAX_PACK_FACTS_PER_SECTION_UPPER_BOUND
    assert MAX_PACK_ITEMS_UPPER_BOUND == 8
    with pytest.raises(ValidationError):
        KnowledgePackSynthesisLimits(max_facts_per_section=0)
    with pytest.raises(ValidationError):
        KnowledgePackSynthesisLimits(max_service_opportunities=9)


def test_provider_neutral_orchestration_has_no_ollama_persistence_api_or_phase2_coupling() -> None:
    source = inspect.getsource(synthesis_module)
    forbidden_terms = [
        "Ollama",
        "httpx",
        "sqlite3",
        "FastAPI",
        "n8n",
        "Playwright",
        "SearchProvider",
        "PageFetcher",
    ]
    for term in forbidden_terms:
        assert term not in source
