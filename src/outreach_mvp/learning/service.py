"""Operator/provider-recorded outcomes. No fabricated delivery or inferred conversions."""

from typing import Literal
from collections import defaultdict

from pydantic import Field, AwareDatetime

from outreach_mvp.campaigns.contract import StrictModel, NonEmptyStr, utc_now
from outreach_mvp.campaigns.store import CampaignError, CampaignConflictError


OutcomeKind = Literal["sent", "delivered", "replied", "positive_reply", "negative_reply", "meeting", "converted", "no_response", "unsubscribe", "failed", "not_now", "wrong_person", "question", "out_of_office"]


class OutcomeRequest(StrictModel):
    idempotency_key: NonEmptyStr
    kind: OutcomeKind
    note: str = Field(default="", max_length=8000)
    revenue: float | None = Field(default=None, ge=0, le=1_000_000_000, allow_inf_nan=False)


class Outcome(StrictModel):
    id: NonEmptyStr
    draft_id: NonEmptyStr
    kind: OutcomeKind
    note: str
    revenue: float | None = None
    source: Literal["operator"] = "operator"
    created_at: AwareDatetime


class LearningService:
    def __init__(self, store, outreach):
        self.store, self.outreach = store, outreach

    def record(self, draft_id, request: OutcomeRequest):
        draft = self.outreach.get(draft_id)
        if request.revenue is not None and request.kind != "converted":
            raise CampaignConflictError("Revenue belongs to a recorded conversion")
        if draft.state not in {"approved", "sent", "replied"} and request.kind != "unsubscribe":
            raise CampaignConflictError("Outcome requires reviewed outreach")
        event = Outcome(id=request.idempotency_key, draft_id=draft_id, kind=request.kind,
                        note=request.note, revenue=request.revenue, created_at=utc_now())
        with self.store.connection() as conn:
            previous = conn.execute("SELECT record_json FROM outreach_outcomes WHERE id=?", (event.id,)).fetchone()
            if previous:
                previous = Outcome.model_validate_json(previous[0])
                if (previous.draft_id, previous.kind, previous.note, previous.revenue) != (draft_id, request.kind, request.note, request.revenue):
                    raise CampaignConflictError("Idempotency key already used for a different event")
                return previous
            sent = conn.execute("SELECT 1 FROM outreach_sends WHERE draft_id=? AND part=0 AND state='sent'", (draft_id,)).fetchone()
            manual_sent = conn.execute("SELECT 1 FROM outreach_outcomes WHERE draft_id=? AND kind='sent'", (draft_id,)).fetchone()
            if not sent and not manual_sent and request.kind not in {"sent", "unsubscribe", "failed"}:
                raise CampaignConflictError("Record actual sending before its outcomes")
            conn.execute("INSERT INTO outreach_outcomes(id,draft_id,kind,record_json) VALUES(?,?,?,?)",
                         (event.id, draft_id, event.kind, event.model_dump_json()))
            if event.kind == "unsubscribe":
                conn.execute("INSERT INTO suppressions(email,reason,created_at) VALUES(?,?,?) ON CONFLICT(email) DO NOTHING",
                             (draft.recipient.casefold().strip(), "Recorded unsubscribe", event.created_at.isoformat()))
                from outreach_mvp.campaigns.contract import Prospect
                row = conn.execute("SELECT record_json FROM prospects WHERE id=?", (draft.prospect_id,)).fetchone()
                domain = Prospect.model_validate_json(row[0]).domain
                conn.execute("INSERT INTO suppressions(email,reason,created_at) VALUES(?,?,?) ON CONFLICT(email) DO NOTHING",
                             ("domain:" + domain, "Business opt-out", event.created_at.isoformat()))
                for row in conn.execute("SELECT id,record_json FROM prospects WHERE domain=?", (domain,)).fetchall():
                    prospect = Prospect.model_validate_json(row["record_json"])
                    prospect.suppressed = True
                    conn.execute("UPDATE prospects SET record_json=? WHERE id=?", (prospect.model_dump_json(), row["id"]))
            if event.kind in {"sent", "replied", "positive_reply", "negative_reply", "unsubscribe", "question", "not_now", "wrong_person"}:
                draft.state = "sent" if event.kind == "sent" else "replied"
                conn.execute("UPDATE outreach_drafts SET state=?,record_json=? WHERE id=?",
                             (draft.state, draft.model_dump_json(), draft.id))
        return event

    def outcomes(self, draft_id=None):
        with self.store.connection() as conn:
            return [Outcome.model_validate_json(row[0]) for row in conn.execute(
                "SELECT record_json FROM outreach_outcomes WHERE (? IS NULL OR draft_id=?) ORDER BY rowid DESC", (draft_id, draft_id))]

    def metrics(self, campaign_id=None):
        drafts = self.outreach.list(campaign_id)
        ids = {d.id for d in drafts}
        events = [e for e in self.outcomes() if e.draft_id in ids]
        with self.store.connection() as conn:
            sent = {r[0] for r in conn.execute("SELECT DISTINCT draft_id FROM outreach_sends WHERE state='sent' AND part=0")} & ids
        sent |= {e.draft_id for e in events if e.kind == "sent"}
        replies = {e.draft_id for e in events if e.kind in {"replied", "positive_reply", "negative_reply", "question", "not_now", "wrong_person", "unsubscribe"}}
        return dict(sent=len(sent), replies=len(replies),
            positive_replies=len({e.draft_id for e in events if e.kind == "positive_reply"}),
            meetings=len({e.draft_id for e in events if e.kind == "meeting"}),
            conversions=len({e.draft_id for e in events if e.kind == "converted"}),
            revenue=sum({e.draft_id: e.revenue or 0 for e in reversed(events) if e.kind == "converted"}.values()),
            reply_rate=round(len(replies) / len(sent), 4) if sent else 0,
            sample_size=len(sent), low_sample=len(sent) < 30)

    def overview(self):
        prospects = self.store.prospects()
        campaigns = self.store.list()
        drafts = self.outreach.list()
        return dict(self.metrics(), total_prospects=len(prospects), new_prospects=sum(p.qualification == "new" for p in prospects),
            qualified_prospects=sum(p.qualification == "qualified" for p in prospects),
            under_audit=sum(p.qualification == "qualified" and p.audit_status == "pending" for p in prospects),
            drafts_ready=len(drafts), pending_approval=sum(d.state == "pending_review" for d in drafts),
            approved=sum(d.state == "approved" for d in drafts), active_campaigns=sum(c.state == "running" for c in campaigns),
            campaigns=[{"id": c.id, "name": c.request.name, "state": c.state, "stage": c.stage} for c in campaigns])

    def compare(self, group_by="campaign"):
        if group_by not in {"campaign", "niche", "profile", "pain", "service", "offer", "message_style", "signal_pattern"}:
            raise CampaignConflictError("Unknown comparison dimension")
        prospects = {p.id: p for p in self.store.prospects()}
        campaigns = {c.id: c for c in self.store.list()}
        events = self.outcomes()
        groups = defaultdict(set)
        for draft in self.outreach.list():
            prospect = prospects[draft.prospect_id]
            campaign = campaigns[draft.campaign_id]
            key = {"campaign": campaign.request.name, "niche": campaign.request.niche, "profile": prospect.profile,
                   "pain": draft.pain, "service": draft.service, "offer": draft.offer,
                   "message_style": "human_edited" if draft.human_edited else "exact_observation_question",
                   "signal_pattern": ", ".join(c.name for c in prospect.score_components if c.value > 0)}[group_by]
            groups[key].add(draft.id)
        with self.store.connection() as conn:
            sent_ids = {r[0] for r in conn.execute("SELECT DISTINCT draft_id FROM outreach_sends WHERE state='sent' AND part=0")}
        sent_ids |= {e.draft_id for e in events if e.kind == "sent"}
        results = []
        for key, ids in groups.items():
            sent = len(ids & sent_ids)
            positive = len({e.draft_id for e in events if e.kind == "positive_reply" and e.draft_id in ids})
            meetings = len({e.draft_id for e in events if e.kind == "meeting" and e.draft_id in ids})
            conversions = len({e.draft_id for e in events if e.kind == "converted" and e.draft_id in ids})
            results.append(dict(group=key, drafts=len(ids), sent=sent, positive_replies=positive, meetings=meetings,
                conversions=conversions, positive_rate=positive / sent if sent else 0, low_sample=sent < 30))
        return results
