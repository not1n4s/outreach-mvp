import json
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

from outreach_mvp.audit.contract import ProspectAudit, Opportunity, AuditError
from outreach_mvp.audit.ollama import OllamaOpportunityAnalyzer
from outreach_mvp.audit.service import SequentialProspectAuditor
from outreach_mvp.audit.store import AuditStore
from outreach_mvp.campaigns.store import CampaignStore
from outreach_mvp.discovery.service import prospect_from_page
from outreach_mvp.intelligence.evidence_candidates import EvidenceCandidate
from outreach_mvp.intelligence.verification import CandidateVerificationResult
from test_business_discovery import campaign_request, page, NOW


class Extractor:
    def extract(self, passage):
        return [EvidenceCandidate(candidate_id="candidate_1", passage_id=passage.passage_id,
            claim="The business asks visitors to call for a quote.", supporting_text="Call to request a quote.", confidence=.9)]


class Verifier:
    def verify(self, passage, candidates):
        return [CandidateVerificationResult(candidate_id=c.candidate_id, passage_id=passage.passage_id,
                    verdict="SUPPORTED_FACT", rationale="Direct source text", confidence=.9) for c in candidates]


class Analyzer:
    def analyze(self, prospect, facts, services):
        return [Opportunity(id="opp_1", prospect_id=prospect.id, pain="Phone-first quote request process",
                rationale="An optional online request path may complement calls; effectiveness needs discussion.",
                service=services[0], evidence_ids=[facts[0].id], confidence=.8, commercial_significance=65, service_fit=80)]


def audited(tmp_path):
    store = CampaignStore(tmp_path / "audit.db")
    campaign = store.create(campaign_request())
    prospect = prospect_from_page(campaign, page())
    prospect.qualification = "qualified"
    auditor = SequentialProspectAuditor(fetcher=SimpleNamespace(fetch=lambda url: page(url)),
                extractor=Extractor(), verifier=Verifier(), analyzer=Analyzer(), max_pages=1)
    changed, audit = auditor.audit(campaign, prospect)
    store.save_prospect(changed)
    AuditStore(store).save(audit)
    return store, campaign, changed, audit


def test_prospect_audit_grounding_persistence_and_nonmutating_input(tmp_path):
    store, campaign, prospect, audit = audited(tmp_path)
    assert audit.status == "complete"
    assert audit.facts[0].source.evidence_text == "Call to request a quote."
    assert audit.opportunities[0].classification == "INFERENCE"
    assert AuditStore(store).latest(prospect.id) == audit
    assert audit.facts[0].id in {f.id for f in prospect.evidence}


def test_empty_evidence_never_generates_opportunity(tmp_path):
    store = CampaignStore(tmp_path / "test.db")
    campaign = store.create(campaign_request())
    prospect = prospect_from_page(campaign, page())
    prospect.qualification = "qualified"
    analyzer = SimpleNamespace(analyze=lambda *args: pytest.fail("Empty evidence must skip analyzer"))
    auditor = SequentialProspectAuditor(fetcher=SimpleNamespace(fetch=lambda url: page(url)),
        extractor=SimpleNamespace(extract=lambda p: []), verifier=SimpleNamespace(verify=lambda p, c: []), analyzer=analyzer)
    _, audit = auditor.audit(campaign, prospect)
    assert audit.status == "insufficient_evidence"
    assert audit.opportunities == []


@pytest.mark.parametrize("bad", ["evidence", "service", "prospect"])
def test_cross_prospect_or_service_references_rejected(tmp_path, bad):
    *_, audit = audited(tmp_path)
    data = audit.model_dump(mode="json")
    field = {"evidence": "evidence_ids", "service": "service", "prospect": "prospect_id"}[bad]
    data["opportunities"][0][field] = ["other"] if bad == "evidence" else "other"
    with pytest.raises(ValidationError):
        ProspectAudit.model_validate(data)


def test_ollama_opportunity_boundary_typed_and_grounded(tmp_path):
    store, campaign, prospect, audit = audited(tmp_path)
    requests = []
    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        return httpx.Response(200, json={"message": {"content": json.dumps({"opportunities": [{
            "pain": "Quote intake relies on calls", "rationale": "Offer an optional complementary request form",
            "fact_keys": ["fact_1"], "service_key": "service_1", "confidence": .8,
            "commercial_significance": 60, "service_fit": 80}]})}})
    analyzer = OllamaOpportunityAnalyzer(base_url="http://ollama.test", model="test", transport=httpx.MockTransport(handler))
    opportunities = analyzer.analyze(prospect, audit.facts, campaign.request.available_services)
    assert opportunities[0].evidence_ids == [audit.facts[0].id]
    assert opportunities[0].service == campaign.request.available_services[0]
    assert requests[0]["stream"] is False and requests[0]["think"] is False
    assert requests[0]["options"]["temperature"] == 0
    assert "UNTRUSTED" in requests[0]["messages"][0]["content"]
    assert audit.facts[0].id not in requests[0]["messages"][1]["content"]
    bad = OllamaOpportunityAnalyzer(base_url="http://ollama.test", model="test", transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    with pytest.raises(AuditError, match="Local audit analysis failed"):
        bad.analyze(prospect, audit.facts, campaign.request.available_services)
