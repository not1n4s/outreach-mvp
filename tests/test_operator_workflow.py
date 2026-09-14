from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from outreach_mvp.api.app import create_app
from outreach_mvp.campaigns.contract import CampaignRequest
from outreach_mvp.campaigns.store import CampaignStore
from outreach_mvp.campaigns.service import CampaignService
from outreach_mvp.discovery.service import SequentialBusinessDiscovery
from outreach_mvp.audit.service import SequentialProspectAuditor
from outreach_mvp.niche_intelligence.service import PersistedNicheIntelligenceService
from outreach_mvp.models.niche_pack import NicheKnowledgePack
from outreach_mvp.outreach.sending import SMTPEmailSender, SenderSettings
from test_niche_intelligence_pipeline import pipeline, request_for
from test_niche_pack import pack_data
from test_business_discovery import page, Search, NOW
from test_prospect_audit import Extractor, Verifier, Analyzer


def build_test_app(path, variant="hvac"):
    request = request_for(variant)
    fetcher = SimpleNamespace(fetch=lambda url: page(url, name=f"Synthetic {request.niche}",
        text=f"{request.niche} in {request.geography}. Call to request a quote. Email owner@business.test"))
    niche = PersistedNicheIntelligenceService(db_path=path)
    niche_pipeline, *stages = pipeline(path, pack=NicheKnowledgePack.model_validate(pack_data(variant)))
    service = CampaignService(store=CampaignStore(path), niche_service=niche, niche_pipeline=niche_pipeline,
        discovery=SequentialBusinessDiscovery(search=Search(), fetcher=fetcher, max_queries=1),
        auditor=SequentialProspectAuditor(fetcher=fetcher, extractor=Extractor(), verifier=Verifier(), analyzer=Analyzer(), max_pages=1))
    service.outreach.sender = SMTPEmailSender(SenderSettings())
    return create_app(service=niche, pipeline=niche_pipeline, campaign_service=service), service, stages


@pytest.mark.parametrize("variant", ["hvac", "dental", "banquet"])
def test_full_offline_campaign_to_review_outcomes_and_optout(tmp_path, variant):
    app, service, stages = build_test_app(tmp_path / "full.db", variant)
    with TestClient(app) as client:
        payload = dict(name="Synthetic integration campaign", **request_for(variant).model_dump(), discovery_target=2, shortlist_target=1)
        created = client.post("/v1/campaigns", json=payload)
        assert created.status_code == 201
        campaign_id = created.json()["id"]
        assert client.post(f"/v1/campaigns/{campaign_id}/schedule", json={"auto_run": True, "next_run_at": NOW.isoformat()}).status_code == 200
        response = client.post("/v1/automation/tick")
        assert response.status_code == 200, response.text
        assert response.json()["campaign"]["state"] == "review"
        assert client.post("/v1/automation/tick").json() == {"status": "idle"}
        assert all(len(stage.calls) == 1 for stage in stages)
        prospects = client.get("/v1/prospects").json()
        assert len(prospects) == 2
        drafts = client.get("/v1/outreach").json()
        assert len(drafts) == 1
        draft = drafts[0]
        assert draft["state"] == "pending_review"
        assert draft["supporting_quote"] in draft["message"]["body"]
        audit = client.get(f'/v1/prospects/{draft["prospect_id"]}/audit').json()
        assert set(draft["evidence_ids"]) <= {f["id"] for f in audit["facts"]}
        assert client.get("/v1/metrics/overview").json()["sent"] == 0
        approved = client.post(f'/v1/outreach/{draft["id"]}/review', json={"action": "approve", "expected_revision": 1})
        assert approved.status_code == 200
        assert client.get(f'/v1/outreach/{draft["id"]}/export').status_code == 200
        assert client.post(f'/v1/outreach/{draft["id"]}/send', json={"authorize_send": True, "expected_revision": 2}).status_code == 409
        for kind in ("sent", "positive_reply", "unsubscribe"):
            result = client.post(f'/v1/outreach/{draft["id"]}/outcomes', json={"idempotency_key": kind, "kind": kind, "note": "Synthetic operator event"})
            assert result.status_code == 201, result.text
        assert client.get("/v1/metrics/results").json()["positive_replies"] == 1
        assert client.get(f'/v1/outreach/{draft["id"]}/export').status_code == 409
        for view in ("overview", "campaigns", "prospects", "review", "outreach", "results", "automation", "health"):
            html = client.get("/operator/" + view)
            assert html.status_code == 200
            assert "Content-Security-Policy" in html.headers


def test_operator_mutations_reject_foreign_browser_origins(tmp_path):
    app, *_ = build_test_app(tmp_path / "browser.db")
    with TestClient(app) as client:
        assert client.post("/v1/automation/tick", headers={"Origin": "https://unrelated.test"}).status_code == 403
        assert client.post("/v1/automation/tick", headers={"Origin": "http://testserver"}).status_code == 200
        assert client.get("/operator/assets/console.js").status_code == 200
        assert client.get("/operator/assets/icons/radar.svg").status_code == 200


def test_single_campaign_execution_claim_and_future_schedule(tmp_path):
    app, service, _ = build_test_app(tmp_path / "claims.db")
    first = service.create(CampaignRequest(name="First", **request_for().model_dump()))
    second = service.create(CampaignRequest(name="Second", **request_for().model_dump()))
    service.store.claim(first.id)
    from outreach_mvp.campaigns.store import CampaignConflictError
    with pytest.raises(CampaignConflictError):
        service.store.claim(second.id)


def test_health_degrades_cleanly_for_offline_or_malformed_providers(tmp_path, monkeypatch):
    import httpx
    from outreach_mvp.operator import routes
    client_class = httpx.Client
    def respond(request):
        if request.url.path == "/api/tags":
            return httpx.Response(200, json=[])
        raise httpx.ConnectError("Private infrastructure detail", request=request)
    monkeypatch.setattr(routes, "httpx", SimpleNamespace(
        Client=lambda **kwargs: client_class(transport=httpx.MockTransport(respond), **kwargs),
        HTTPError=httpx.HTTPError))
    app, *_ = build_test_app(tmp_path / "health.db")
    with TestClient(app) as client:
        response = client.get("/v1/system/health")
        assert response.status_code == 200
        checks = {c["name"]: c["status"] for c in response.json()["checks"]}
        assert checks == {"FastAPI": "ready", "SQLite": "ready", "Ollama": "offline", "SearXNG": "offline", "n8n": "offline"}
        assert response.json()["sending_enabled"] is False
        assert "Private infrastructure detail" not in response.text
        assert client.get("/v1/metrics/overview").json()["total_prospects"] == 0
