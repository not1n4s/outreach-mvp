"""Sequential campaign application service; providers are injected."""

from outreach_mvp.campaigns.contract import Campaign, CampaignRequest
from outreach_mvp.campaigns.store import CampaignStore, CampaignError, CampaignConflictError
from outreach_mvp.niche_intelligence.contract import NicheIntelligenceRequest, NicheIntelligenceError
from outreach_mvp.niche_intelligence.pipeline import NicheIntelligencePipelineError


class CampaignService:
    def __init__(self, *, store: CampaignStore, niche_service, niche_pipeline, discovery, qualifier=None, auditor=None):
        self.store = store
        self.niche_service, self.niche_pipeline = niche_service, niche_pipeline
        self.discovery = discovery
        if qualifier is None:
            from outreach_mvp.qualification.service import DeterministicProspectQualifier
            qualifier = DeterministicProspectQualifier()
        self.qualifier = qualifier
        self.auditor = auditor
        from outreach_mvp.audit.store import AuditStore
        self.audit_store = AuditStore(store)
        from outreach_mvp.outreach.service import OutreachService
        self.outreach = OutreachService(store, self.audit_store)
        from outreach_mvp.learning.service import LearningService
        self.learning = LearningService(store, self.outreach)

    def create(self, request: CampaignRequest) -> Campaign:
        return self.store.create(request)

    def pause(self, campaign_id: str) -> Campaign:
        campaign = self.store.get(campaign_id)
        if campaign.state not in {"running", "pending"}:
            raise CampaignConflictError("Campaign cannot pause from current state")
        campaign.state = "paused"
        campaign.auto_run = False
        return self.store.save(campaign)

    def run(self, campaign_id: str) -> Campaign:
        campaign = self.store.claim(campaign_id)
        try:
            request = NicheIntelligenceRequest(**campaign.request.model_dump(include={"niche", "geography", "available_services", "campaign_constraints"}))
            if campaign.niche_run_id is None:
                run = self.niche_service.start(request)
                campaign.niche_run_id = run.run_id
                self.store.save(campaign)
            result = self.niche_pipeline.execute(campaign.niche_run_id)
            if result.pack is None:
                raise CampaignError("Niche intelligence did not produce a complete pack")
            if self.store.get(campaign_id).state == "paused":
                return self.store.get(campaign_id)
            campaign.stage = "Discovery"
            self.store.save(campaign)
            discovery = self.discovery.discover(campaign, on_prospect=self.store.save_prospect,
                should_stop=lambda: self.store.get(campaign_id).state == "paused")
            if self.store.get(campaign_id).state == "paused":
                return self.store.get(campaign_id)
            campaign.issues = discovery.issues
            campaign.stage = "Qualification"
            self.store.save(campaign)
            qualified = self.qualifier.qualify(campaign, self.store.prospects(campaign.id))
            for prospect in qualified:
                self.store.save_prospect(prospect)
            if self.auditor is not None:
                from outreach_mvp.audit.contract import AuditError
                campaign.stage = "Deep Audit"
                self.store.save(campaign)
                for prospect in qualified:
                    if self.store.get(campaign.id).state == "paused":
                        return self.store.get(campaign.id)
                    if prospect.qualification != "qualified":
                        continue
                    try:
                        prospect, audit = self.auditor.audit(campaign, prospect)
                        self.store.save_prospect(prospect)
                        self.audit_store.save(audit)
                        self.outreach.generate(prospect, audit)
                    except AuditError:
                        prospect.audit_status = "failed"
                        self.store.save_prospect(prospect)
                        campaign.issues.append("A prospect audit failed; no opportunity fabricated.")
            campaign.state = "review"
            campaign.stage = "Review" if self.auditor else "Qualification complete"
            return self.store.save(campaign)
        except (CampaignError, NicheIntelligenceError, NicheIntelligencePipelineError) as exc:
            campaign.state = "failed"
            campaign.issues = ["Campaign could not complete the current stage. Review local provider availability or create a new campaign."]
            self.store.save(campaign)
            raise CampaignError("Campaign execution failed") from exc
