"""Deterministic evidence-bound messages and durable human approval."""

from outreach_mvp.campaigns.contract import stable_id, utc_now
from outreach_mvp.campaigns.store import CampaignError, CampaignConflictError, CampaignNotFoundError
from outreach_mvp.outreach.contract import OutreachDraft, Message, ReviewDecision
from outreach_mvp.outreach.sending import SMTPEmailSender, SenderSettings


class OutreachService:
    def __init__(self, store, audit_store, sender=None):
        self.store, self.audit_store = store, audit_store
        self.sender = sender or SMTPEmailSender(SenderSettings.from_environment())

    def generate(self, prospect, audit):
        if prospect.suppressed or prospect.qualification != "qualified" or audit.status != "complete" or not audit.opportunities:
            return None
        if audit.prospect_id != prospect.id or audit.campaign_id != prospect.campaign_id:
            raise CampaignError("Audit does not belong to draft prospect")
        recipients = [c for c in prospect.contacts if c.kind == "email"]
        if not recipients:
            return None
        recipient = recipients[0]
        if self.is_suppressed(recipient.value, prospect.domain):
            return None
        opportunity = max(audit.opportunities, key=lambda o: o.confidence * o.commercial_significance * o.service_fit)
        if opportunity.confidence < .65 or opportunity.service_fit < 60:
            return None
        facts = {f.id: f for f in audit.facts}
        quote = facts[opportunity.evidence_ids[0]].source.evidence_text
        # Copy the exact observation. Commercial interpretation stays in the review card.
        offer = f"Explore {opportunity.service} for the process described on {prospect.name}'s website."
        draft = OutreachDraft(id=stable_id("draft", prospect.id), prospect_id=prospect.id, campaign_id=prospect.campaign_id,
            recipient=recipient.value, contact_evidence_id=recipient.evidence_id, opportunity_id=opportunity.id,
            pain=opportunity.pain, service=opportunity.service, offer=offer, evidence_ids=opportunity.evidence_ids,
            supporting_quote=quote,
            message=Message(subject=f"{prospect.name[:90]}: {opportunity.service[:75]}", body=(
                f'Hello {prospect.name} team,\n\nOn your website I noticed: "{quote}"\n\n'
                f'I offer {opportunity.service}. Would it be useful to discuss a small, focused improvement around that process? '
                'I would first check what you already have in place before suggesting a change.')),
            followups=[
                Message(subject=f"Following up: {prospect.name[:100]}", body=f'Hello {prospect.name} team,\n\nFollowing up on the process your website describes: "{quote}"\n\nWould a brief discussion of {opportunity.service} be useful, or is this already handled?'),
                Message(subject=f"Closing the loop: {prospect.name[:100]}", body=f'Hello {prospect.name} team,\n\nOne final note about "{quote}" and the possible {opportunity.service} discussion.\n\nNo problem if this is not a priority. I will leave it here unless you would like to explore it.')],
            created_at=utc_now())
        self.validate(draft)
        with self.store.connection() as conn:
            conn.execute("INSERT INTO outreach_drafts(id,prospect_id,campaign_id,state,revision,record_json) VALUES(?,?,?,?,?,?) ON CONFLICT(prospect_id) DO NOTHING",
                         (draft.id, draft.prospect_id, draft.campaign_id, draft.state, draft.revision, draft.model_dump_json()))
        return self.get(draft.id)

    def get(self, draft_id):
        with self.store.connection() as conn:
            row = conn.execute("SELECT record_json FROM outreach_drafts WHERE id=?", (draft_id,)).fetchone()
            if row is None:
                raise CampaignNotFoundError("Draft not found")
            return OutreachDraft.model_validate_json(row[0])

    def list(self, campaign_id=None):
        with self.store.connection() as conn:
            return [OutreachDraft.model_validate_json(r[0]) for r in conn.execute(
                "SELECT record_json FROM outreach_drafts WHERE (? IS NULL OR campaign_id=?) ORDER BY rowid DESC", (campaign_id, campaign_id))]

    def is_suppressed(self, email, domain=None):
        with self.store.connection() as conn:
            return conn.execute("SELECT 1 FROM suppressions WHERE email IN (?,?)", (email.casefold().strip(), "domain:" + (domain or ""))).fetchone() is not None

    def suppress(self, email, reason="Operator suppression"):
        with self.store.connection() as conn:
            conn.execute("INSERT INTO suppressions(email,reason,created_at) VALUES(?,?,?) ON CONFLICT(email) DO NOTHING",
                         (email.casefold().strip(), reason, utc_now().isoformat()))

    def validate(self, draft):
        prospect = self.store.prospect(draft.prospect_id)
        campaign = self.store.get(prospect.campaign_id)
        audit = self.audit_store.latest(prospect.id)
        if draft.campaign_id != campaign.id or prospect.suppressed or self.is_suppressed(draft.recipient, prospect.domain):
            raise CampaignConflictError("Draft prospect identity or suppression check failed")
        if prospect.qualification != "qualified" or audit is None or audit.status != "complete":
            raise CampaignConflictError("Draft requires a qualified, audited prospect")
        opportunities = {o.id: o for o in audit.opportunities}
        selected = opportunities.get(draft.opportunity_id)
        if selected is None or selected.service != draft.service or draft.service not in campaign.request.available_services:
            raise CampaignError("Draft service must match audited opportunity")
        facts = {f.id: f for f in audit.facts}
        if set(draft.evidence_ids) != set(selected.evidence_ids) or not set(draft.evidence_ids).issubset(facts):
            raise CampaignError("Draft lacks prospect-specific audited evidence")
        current_facts = {f.id: f.model_dump(mode="json") for f in prospect.evidence}
        if any(current_facts.get(i) != facts[i].model_dump(mode="json") for i in draft.evidence_ids):
            raise CampaignError("Draft evidence no longer matches the current prospect record")
        if selected.pain != draft.pain:
            raise CampaignError("Draft opportunity has changed since generation")
        if not any(draft.supporting_quote == facts[i].source.evidence_text for i in draft.evidence_ids):
            raise CampaignError("Draft observation must match exact prospect evidence")
        if not any(c.kind == "email" and c.value == draft.recipient and c.evidence_id == draft.contact_evidence_id for c in prospect.contacts):
            raise CampaignError("Recipient must match extracted prospect contact")
        if draft.supporting_quote not in draft.message.body:
            raise CampaignError("The final message must retain its evidenced observation")

    def review(self, draft_id, decision: ReviewDecision):
        draft = self.get(draft_id)
        if draft.revision != decision.expected_revision or draft.state not in {"pending_review", "approved", "rejected"}:
            raise CampaignConflictError("Stale revision or non-reviewable message")
        if decision.message is not None:
            draft.message = decision.message
            draft.human_edited = True
        if decision.followups is not None:
            draft.followups = decision.followups
            draft.human_edited = True
        draft.state = {"approve": "approved", "reject": "rejected", "edit": "pending_review"}[decision.action]
        if decision.action != "reject":
            self.validate(draft)
        draft.revision += 1
        draft.reviewed_at = utc_now()
        with self.store.connection() as conn:
            cursor = conn.execute("UPDATE outreach_drafts SET state=?,revision=?,record_json=? WHERE id=? AND revision=? "
                "AND NOT EXISTS(SELECT 1 FROM outreach_sends WHERE draft_id=outreach_drafts.id AND state='sending')",
                (draft.state, draft.revision, draft.model_dump_json(), draft.id, decision.expected_revision))
            if cursor.rowcount != 1:
                raise CampaignConflictError("Another review changed this draft")
        return draft

    def export(self, draft_id, part=0):
        draft = self.get(draft_id)
        self.validate(draft)
        if draft.state not in {"approved", "sent"} or part not in (0, 1, 2):
            raise CampaignConflictError("Approve messages before exporting")
        return self.sender.message(draft, part).as_bytes()

    def send(self, draft_id, request):
        if request.authorize_send is not True:
            raise CampaignConflictError("Explicit send authorization required")
        draft = self.get(draft_id)
        self.validate(draft)
        if not self.sender.ready:
            raise CampaignConflictError("Sending is disabled; configure an existing mailbox explicitly")
        if draft.revision != request.expected_revision or draft.state not in {"approved", "sent"}:
            raise CampaignConflictError("Sending requires current human approval")
        with self.store.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            current = conn.execute("SELECT state,revision FROM outreach_drafts WHERE id=?", (draft.id,)).fetchone()
            if current["revision"] != draft.revision or current["state"] not in {"approved", "sent"}:
                raise CampaignConflictError("Approval changed")
            if conn.execute("SELECT 1 FROM suppressions WHERE email=?", (draft.recipient.casefold().strip(),)).fetchone():
                raise CampaignConflictError("Recipient is suppressed")
            if conn.execute("SELECT 1 FROM outreach_sends WHERE draft_id=? AND part=?", (draft.id, request.part)).fetchone():
                raise CampaignConflictError("This message already has a send attempt; automatic retry is forbidden")
            manual_sent = conn.execute("SELECT 1 FROM outreach_outcomes WHERE draft_id=? AND kind='sent'", (draft.id,)).fetchone()
            if request.part == 0 and manual_sent:
                raise CampaignConflictError("Initial message was already recorded as sent")
            if request.part and not (request.part == 1 and manual_sent) and not conn.execute("SELECT 1 FROM outreach_sends WHERE draft_id=? AND part=? AND state='sent'", (draft.id, request.part - 1)).fetchone():
                raise CampaignConflictError("Send sequence must be ordered")
            conn.execute("INSERT INTO outreach_sends(draft_id,part,state,created_at) VALUES(?,?,'sending',?)", (draft.id, request.part, utc_now().isoformat()))
        try:
            self.sender.send(draft, request.part)
        except CampaignError:
            with self.store.connection() as conn:
                conn.execute("UPDATE outreach_sends SET state='unknown' WHERE draft_id=? AND part=?", (draft.id, request.part))
            raise
        draft.state = "sent"
        with self.store.connection() as conn:
            conn.execute("UPDATE outreach_sends SET state='sent' WHERE draft_id=? AND part=?", (draft.id, request.part))
            conn.execute("UPDATE outreach_drafts SET state=?,record_json=? WHERE id=?", (draft.state, draft.model_dump_json(), draft.id))
        return draft
