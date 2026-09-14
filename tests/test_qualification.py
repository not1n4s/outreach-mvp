import pytest

from outreach_mvp.campaigns.store import CampaignStore
from outreach_mvp.discovery.service import prospect_from_page
from outreach_mvp.qualification.service import DeterministicProspectQualifier
from test_business_discovery import campaign_request, page


def test_qualification_is_bounded_explained_and_nonmutating(tmp_path):
    campaign = CampaignStore(tmp_path / "test.db").create(campaign_request())
    inputs = [prospect_from_page(campaign, page(f"https://business{i}.test/")) for i in range(3)]
    before = [p.model_dump() for p in inputs]
    results = DeterministicProspectQualifier().qualify(campaign, inputs)
    assert sum(p.qualification == "qualified" for p in results) == 1
    for result in results:
        assert sum(c.weight for c in result.score_components) == 100
        assert result.score == sum(c.weight * c.value for c in result.score_components)
        assert all(set(c.evidence_ids) <= {f.id for f in result.evidence} for c in result.score_components)
    assert [p.model_dump() for p in inputs] == before


def test_struggling_viable_not_rejected_and_unknown_geography_held(tmp_path):
    campaign = CampaignStore(tmp_path / "test.db").create(campaign_request())
    p = prospect_from_page(campaign, page(text="HVAC contractors in Ohio with scheduling difficulty. Contact owner@business.test"))
    result = DeterministicProspectQualifier().qualify(campaign, [p])[0]
    assert result.profile == "struggling_viable"
    assert result.qualification == "qualified"
    campaign.request.geography = "Florida"
    assert DeterministicProspectQualifier().qualify(campaign, [p])[0].qualification == "hold"


def test_suppression_and_prospect_identity_are_enforced(tmp_path):
    campaign = CampaignStore(tmp_path / "test.db").create(campaign_request())
    p = prospect_from_page(campaign, page())
    p.suppressed = True
    assert DeterministicProspectQualifier().qualify(campaign, [p])[0].profile == "reject"
    p.campaign_id = "other"
    with pytest.raises(ValueError):
        DeterministicProspectQualifier().qualify(campaign, [p])
