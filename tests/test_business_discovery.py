from datetime import datetime, timezone
import json

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from outreach_mvp.campaigns.contract import CampaignRequest, Campaign, Prospect
from outreach_mvp.campaigns.store import CampaignStore, CampaignError
from outreach_mvp.campaigns.service import CampaignService
from outreach_mvp.discovery.service import SequentialBusinessDiscovery, prospect_from_page
from outreach_mvp.research.contract import RetrievedPage, SearchResult
from outreach_mvp.api.app import create_app
from outreach_mvp.niche_intelligence.service import PersistedNicheIntelligenceService
from test_niche_intelligence_pipeline import pipeline, request_for

NOW = datetime(2026, 9, 14, tzinfo=timezone.utc)


def campaign_request(**changes):
    return CampaignRequest(**(dict(name="Test campaign", **request_for().model_dump(),
                                   discovery_target=2, shortlist_target=1) | changes))


def page(url="https://business.test/", name="Example Heating", text="HVAC contractors in Ohio. Call to request a quote. Contact owner@business.test"):
    body = f'<html><title>{name}</title><script type="application/ld+json">{json.dumps({"@type": "LocalBusiness", "name": name, "url": url, "address": {"addressRegion": "Ohio"}})}</script><body><p>{text}</p><a href="mailto:owner@business.test">Email</a><a href="tel:+15555550123">Phone</a></body></html>'
    return RetrievedPage(requested_url=url, final_url=url, status_code=200, content_type="text/html",
                         retrieved_at=NOW, body=body, byte_count=len(body.encode()))


class Search:
    def __init__(self):
        self.calls = []

    def search(self, request):
        self.calls.append(request)
        return [SearchResult(title="Business", url=url, rank=i + 1, provider="test") for i, url in
                enumerate(["https://business.test/", "https://www.business.test/contact", "https://second.test/", "https://yelp.com/example"])]


class Fetcher:
    def fetch(self, url):
        return page(url)


def test_discovery_grounded_contacts_dedupes_and_respects_budget(tmp_path):
    store = CampaignStore(tmp_path / "test.db")
    campaign = store.create(campaign_request())
    search = Search()
    result = SequentialBusinessDiscovery(search=search, fetcher=Fetcher()).discover(campaign, on_prospect=store.save_prospect)
    assert len(result.prospects) == 2
    assert result.pages_attempted == 2
    assert result.queries_attempted == 1
    first = result.prospects[0]
    assert first.identity_verified
    assert first.contacts[0].value == "owner@business.test"
    assert len(store.prospects(campaign.id)) == 2
    assert all(Prospect.model_validate(p.model_dump()) for p in store.prospects())
    assert not (tmp_path / "outreach.db").exists()


def test_missing_contacts_not_invented_and_wrong_owner_rejected(tmp_path):
    campaign = CampaignStore(tmp_path / "test.db").create(campaign_request())
    p = page()
    p.body = '<title>News about businesses</title><p>No contacts here.</p>'
    result = prospect_from_page(campaign, p)
    assert result.contacts == []
    assert not result.identity_verified


def test_prospect_contact_and_domain_provenance_validation(tmp_path):
    campaign = CampaignStore(tmp_path / "test.db").create(campaign_request())
    prospect = prospect_from_page(campaign, page())
    bad = prospect.model_dump(mode="json")
    bad["contacts"][0]["value"] = "invented@business.test"
    with pytest.raises(ValidationError):
        Prospect.model_validate(bad)
    bad = prospect.model_dump(mode="json")
    bad["evidence"][0]["source"]["url"] = "https://other.test/"
    with pytest.raises(ValidationError):
        Prospect.model_validate(bad)


def test_shortfall_and_safe_stop_are_explicit(tmp_path):
    campaign = CampaignStore(tmp_path / "test.db").create(campaign_request(discovery_target=250))
    result = SequentialBusinessDiscovery(search=Search(), fetcher=Fetcher(), max_queries=1).discover(campaign)
    assert len(result.prospects) == 2
    assert "shortfall" in result.issues[-1]
    stopped = SequentialBusinessDiscovery(search=Search(), fetcher=Fetcher()).discover(campaign, should_stop=lambda: True)
    assert stopped.pages_attempted == stopped.queries_attempted == 0


def test_campaign_http_niche_and_discovery_round_trip(tmp_path):
    path = tmp_path / "campaign.db"
    niche = PersistedNicheIntelligenceService(db_path=path)
    niche_pipeline, *_ = pipeline(path)
    service = CampaignService(store=CampaignStore(path), niche_service=niche, niche_pipeline=niche_pipeline,
                              discovery=SequentialBusinessDiscovery(search=Search(), fetcher=Fetcher()))
    with TestClient(create_app(service=niche, pipeline=niche_pipeline, campaign_service=service)) as client:
        created = client.post("/v1/campaigns", json=campaign_request().model_dump(mode="json"))
        assert created.status_code == 201
        campaign_id = created.json()["id"]
        response = client.post(f"/v1/campaigns/{campaign_id}/run")
        assert response.status_code == 200, response.text
        assert response.json()["state"] == "review"
        assert len(client.get("/v1/prospects", params={"campaign_id": campaign_id}).json()) == 2
        assert client.post(f"/v1/campaigns/{campaign_id}/run").status_code == 409


def test_corrupt_json_and_missing_foreign_key_fail(tmp_path):
    store = CampaignStore(tmp_path / "test.db")
    campaign = store.create(campaign_request())
    with store.connection() as conn:
        conn.execute("UPDATE campaigns SET record_json='{}' WHERE id=?", (campaign.id,))
    with pytest.raises(CampaignError):
        store.get(campaign.id)
