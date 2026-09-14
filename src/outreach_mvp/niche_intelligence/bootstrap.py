"""Concrete local Phase 1 Niche Intelligence composition."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone

from outreach_mvp.config import Settings, load_config
from outreach_mvp.intelligence.fact_promotion import DeterministicFactPromoter
from outreach_mvp.intelligence.knowledge_pack_synthesis import (
    KnowledgePackSynthesisLimits,
    SequentialKnowledgePackSynthesizer,
)
from outreach_mvp.intelligence.ollama import OllamaEvidenceCandidateExtractor
from outreach_mvp.intelligence.ollama_core_synthesis import OllamaCoreFindingSynthesizer
from outreach_mvp.intelligence.ollama_pack_synthesis import OllamaHeterogeneousPackSynthesizer
from outreach_mvp.intelligence.ollama_relevance import OllamaFactRelevanceEvaluator
from outreach_mvp.intelligence.ollama_verifier import OllamaEvidenceCandidateVerifier
from outreach_mvp.intelligence.research_execution import (
    ResearchExecutionLimits,
    SequentialResearchQueryExecutor,
)
from outreach_mvp.intelligence.research_plan import BaselineResearchPlanner
from outreach_mvp.intelligence.research_plan_execution import (
    ResearchPlanExecutionLimits,
    SequentialResearchPlanExecutor,
)
from outreach_mvp.intelligence.research_plan_relevance import (
    ResearchPlanRelevanceLimits,
    SequentialResearchPlanRelevanceAnalyzer,
)
from outreach_mvp.niche_intelligence.pipeline import (
    SequentialNicheIntelligencePipeline,
    SqliteNicheIntelligencePipelineStore,
)
from outreach_mvp.research.extraction import BasicContentExtractor
from outreach_mvp.research.fetcher import HttpPageFetcher
from outreach_mvp.research.passages import BasicPassageSegmenter
from outreach_mvp.research.searxng import SearXNGSearchProvider


def build_default_niche_intelligence_pipeline(
    *,
    settings: Settings | None = None,
    clock: Callable[[], datetime] | None = None,
) -> SequentialNicheIntelligencePipeline:
    """Build the local zero-cost Phase 1 pipeline for API/bootstrap use."""

    resolved_settings = settings or load_config()
    resolved_clock = clock or (lambda: datetime.now(timezone.utc))
    query_executor = SequentialResearchQueryExecutor(
        search_provider=SearXNGSearchProvider(base_url=resolved_settings.searxng_url),
        page_fetcher=HttpPageFetcher(),
        content_extractor=BasicContentExtractor(clock=resolved_clock),
        passage_segmenter=BasicPassageSegmenter(),
        candidate_extractor=OllamaEvidenceCandidateExtractor(
            base_url=resolved_settings.ollama_url,
            model=resolved_settings.evidence_model,
        ),
        candidate_verifier=OllamaEvidenceCandidateVerifier(
            base_url=resolved_settings.ollama_url,
            model=resolved_settings.evidence_model,
        ),
        fact_promoter=DeterministicFactPromoter(),
        limits=ResearchExecutionLimits(),
    )
    plan_executor = SequentialResearchPlanExecutor(
        query_executor=query_executor,
        limits=ResearchPlanExecutionLimits(),
    )
    relevance_analyzer = SequentialResearchPlanRelevanceAnalyzer(
        evaluator=OllamaFactRelevanceEvaluator(
            base_url=resolved_settings.ollama_url,
            model=resolved_settings.evidence_model,
        ),
        limits=ResearchPlanRelevanceLimits(),
    )
    synthesizer = SequentialKnowledgePackSynthesizer(
        core_synthesizer=OllamaCoreFindingSynthesizer(
            base_url=resolved_settings.ollama_url,
            model=resolved_settings.evidence_model,
        ),
        heterogeneous_synthesizer=OllamaHeterogeneousPackSynthesizer(
            base_url=resolved_settings.ollama_url,
            model=resolved_settings.evidence_model,
        ),
        clock=resolved_clock,
        limits=KnowledgePackSynthesisLimits(),
    )
    return SequentialNicheIntelligencePipeline(
        store=SqliteNicheIntelligencePipelineStore(db_path=resolved_settings.db_path),
        planner=BaselineResearchPlanner(),
        plan_executor=plan_executor,
        relevance_analyzer=relevance_analyzer,
        synthesizer=synthesizer,
        clock=resolved_clock,
    )
