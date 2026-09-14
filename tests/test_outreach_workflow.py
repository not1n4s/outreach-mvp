from types import SimpleNamespace

import pytest

from outreach_mvp.campaigns.store import CampaignError, CampaignConflictError
from outreach_mvp.outreach.service import OutreachService
from outreach_mvp.outreach.sending import SMTPEmailSender, SenderSettings
from outreach_mvp.outreach.contract import ReviewDecision, SendRequest, Message
from outreach_mvp.audit.store import AuditStore
from test_prospect_audit import audited


def drafts(tmp_path):
    store, campaign, prospect, audit = audited(tmp_path)
    service = OutreachService(store, AuditStore(store), sender=SMTPEmailSender(SenderSettings()))
    draft = service.generate(prospect, audit)
    return service, draft, prospect, audit


def test_evidence_bound_unique_draft_and_followups_require_review(tmp_path):
    service, draft, prospect, audit = drafts(tmp_path)
    assert draft.state == "pending_review"
    assert draft.prospect_id == prospect.id
    assert draft.recipient in {c.value for c in prospect.contacts}
    assert draft.supporting_quote in draft.message.body
    assert len(draft.followups) == 2
    assert len(service.list()) == 1
    assert service.generate(prospect, audit).id == draft.id
    with pytest.raises(CampaignConflictError):
        service.export(draft.id)


def test_no_contact_or_no_pain_means_no_outreach(tmp_path):
    service, draft, prospect, audit = drafts(tmp_path)
    prospect.contacts = []
    assert service.generate(prospect, audit) is None
    audit.opportunities = []
    assert service.generate(prospect, audit) is None


def test_edit_invalidates_approval_and_stale_reviews_fail(tmp_path):
    service, draft, *_ = drafts(tmp_path)
    approved = service.review(draft.id, ReviewDecision(action="approve", expected_revision=1))
    assert approved.state == "approved"
    assert b"To: owner@business.test" in service.export(draft.id)
    with pytest.raises(CampaignConflictError):
        service.review(draft.id, ReviewDecision(action="approve", expected_revision=1))
    edited = service.review(draft.id, ReviewDecision(action="edit", expected_revision=2,
        message=Message(subject="A revised subject", body=draft.message.body)))
    assert edited.state == "pending_review" and edited.human_edited
    with pytest.raises(CampaignError):
        service.review(draft.id, ReviewDecision(action="edit", expected_revision=3,
            message=Message(subject="Unsupported", body="Generic niche blast without source")))


def test_suppression_blocks_approval_export_and_send(tmp_path):
    service, draft, *_ = drafts(tmp_path)
    service.suppress(draft.recipient.upper())
    with pytest.raises(CampaignConflictError):
        service.review(draft.id, ReviewDecision(action="approve", expected_revision=1))
    with pytest.raises(CampaignConflictError):
        service.send(draft.id, SendRequest(authorize_send=True, expected_revision=1))


def test_sender_disabled_and_no_automatic_delivery(tmp_path):
    service, draft, *_ = drafts(tmp_path)
    service.review(draft.id, ReviewDecision(action="approve", expected_revision=1))
    with pytest.raises(CampaignConflictError, match="disabled"):
        service.send(draft.id, SendRequest(authorize_send=True, expected_revision=2))
    with service.store.connection() as conn:
        assert conn.execute("SELECT count(*) FROM outreach_sends").fetchone()[0] == 0


def test_explicit_fake_delivery_is_once_and_followups_are_ordered(tmp_path):
    service, draft, *_ = drafts(tmp_path)
    calls = []
    service.sender = SimpleNamespace(ready=True, send=lambda d, p: calls.append((d.id, p)))
    approved = service.review(draft.id, ReviewDecision(action="approve", expected_revision=1))
    with pytest.raises(CampaignConflictError):
        service.send(draft.id, SendRequest(authorize_send=True, expected_revision=approved.revision, part=1))
    result = service.send(draft.id, SendRequest(authorize_send=True, expected_revision=approved.revision))
    assert result.state == "sent"
    with pytest.raises(CampaignConflictError):
        service.send(draft.id, SendRequest(authorize_send=True, expected_revision=approved.revision))
    assert calls == [(draft.id, 0)]


def test_ambiguous_delivery_is_not_retried(tmp_path):
    service, draft, *_ = drafts(tmp_path)
    def fail(*args):
        raise CampaignError("SMTP failure")
    service.sender = SimpleNamespace(ready=True, send=fail)
    service.review(draft.id, ReviewDecision(action="approve", expected_revision=1))
    with pytest.raises(CampaignError):
        service.send(draft.id, SendRequest(authorize_send=True, expected_revision=2))
    with service.store.connection() as conn:
        assert conn.execute("SELECT state FROM outreach_sends").fetchone()[0] == "unknown"
    with pytest.raises(CampaignConflictError):
        service.send(draft.id, SendRequest(authorize_send=True, expected_revision=2))


def test_removed_or_changed_prospect_evidence_blocks_approval(tmp_path):
    service, draft, prospect, audit = drafts(tmp_path)
    prospect.evidence = [fact for fact in prospect.evidence if fact.id not in draft.evidence_ids]
    service.store.save_prospect(prospect)
    with pytest.raises(CampaignError):
        service.review(draft.id, ReviewDecision(action="approve", expected_revision=1))
