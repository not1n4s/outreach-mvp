"""Concrete local campaign composition. Construction performs no external calls."""

from outreach_mvp.audit.ollama import OllamaOpportunityAnalyzer
from outreach_mvp.audit.service import SequentialProspectAuditor
from outreach_mvp.campaigns.service import CampaignService
from outreach_mvp.campaigns.store import CampaignStore
from outreach_mvp.discovery.service import SequentialBusinessDiscovery
from outreach_mvp.intelligence.ollama import OllamaEvidenceCandidateExtractor
from outreach_mvp.intelligence.ollama_verifier import OllamaEvidenceCandidateVerifier
from outreach_mvp.research.fetcher import HttpPageFetcher
from outreach_mvp.research.searxng import SearXNGSearchProvider


def build_campaign_service(settings, niche_service, niche_pipeline):
    fetcher = HttpPageFetcher()
    model = dict(base_url=settings.ollama_url, model=settings.evidence_model)
    return CampaignService(store=CampaignStore(settings.db_path), niche_service=niche_service, niche_pipeline=niche_pipeline,
        discovery=SequentialBusinessDiscovery(search=SearXNGSearchProvider(base_url=settings.searxng_url), fetcher=fetcher),
        auditor=SequentialProspectAuditor(fetcher=fetcher, extractor=OllamaEvidenceCandidateExtractor(**model),
            verifier=OllamaEvidenceCandidateVerifier(**model), analyzer=OllamaOpportunityAnalyzer(**model)))
