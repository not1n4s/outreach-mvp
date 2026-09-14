"""Append-only validated audit snapshots."""

from outreach_mvp.audit.contract import ProspectAudit
from outreach_mvp.campaigns.store import CampaignError


class AuditStore:
    def __init__(self, campaign_store):
        self.campaign_store = campaign_store

    def save(self, audit: ProspectAudit):
        audit = ProspectAudit.model_validate(audit.model_dump(mode="json"))
        prospect = self.campaign_store.prospect(audit.prospect_id)
        campaign = self.campaign_store.get(prospect.campaign_id)
        canonical = {f.id: f.model_dump(mode="json") for f in prospect.evidence}
        if audit.campaign_id != campaign.id or audit.domain != prospect.domain or audit.available_services != campaign.request.available_services:
            raise CampaignError("Audit identity does not match prospect")
        if any(canonical.get(f.id) != f.model_dump(mode="json") for f in audit.facts):
            raise CampaignError("Audit facts must match persisted prospect evidence")
        with self.campaign_store.connection() as conn:
            conn.execute("INSERT INTO prospect_audits(prospect_id,record_json) VALUES(?,?)", (audit.prospect_id, audit.model_dump_json()))

    def latest(self, prospect_id):
        with self.campaign_store.connection() as conn:
            row = conn.execute("SELECT record_json FROM prospect_audits WHERE prospect_id=? ORDER BY id DESC LIMIT 1", (prospect_id,)).fetchone()
            return ProspectAudit.model_validate_json(row[0]) if row else None
