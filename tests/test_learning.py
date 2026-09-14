import pytest

from outreach_mvp.learning.service import LearningService, OutcomeRequest
from outreach_mvp.outreach.contract import ReviewDecision
from outreach_mvp.campaigns.store import CampaignConflictError
from test_outreach_workflow import drafts


def test_outcomes_idempotency_metrics_and_suppression(tmp_path):
    outreach, draft, *_ = drafts(tmp_path)
    learning = LearningService(outreach.store, outreach)
    outreach.review(draft.id, ReviewDecision(action="approve", expected_revision=1))
    with pytest.raises(CampaignConflictError):
        learning.record(draft.id, OutcomeRequest(idempotency_key="premature", kind="positive_reply"))
    request = OutcomeRequest(idempotency_key="manual_sent", kind="sent", note="Sent manually from existing mailbox")
    first = learning.record(draft.id, request)
    assert learning.record(draft.id, request) == first
    with pytest.raises(CampaignConflictError):
        learning.record(draft.id, request.model_copy(update={"kind": "failed"}))
    for kind in ("replied", "positive_reply", "meeting", "converted", "unsubscribe"):
        learning.record(draft.id, OutcomeRequest(idempotency_key=kind, kind=kind, revenue=200 if kind == "converted" else None))
    metrics = learning.metrics()
    assert (metrics["sent"], metrics["replies"], metrics["positive_replies"], metrics["meetings"], metrics["conversions"]) == (1, 1, 1, 1, 1)
    assert metrics["revenue"] == 200 and metrics["low_sample"]
    assert outreach.is_suppressed(draft.recipient)
    with pytest.raises(CampaignConflictError):
        outreach.export(draft.id)


def test_learning_dimensions_use_real_metadata_and_empty_is_zero(tmp_path):
    outreach, draft, prospect, _ = drafts(tmp_path)
    learning = LearningService(outreach.store, outreach)
    assert learning.metrics()["sent"] == 0
    for dimension in ("campaign", "niche", "profile", "pain", "service", "offer", "message_style", "signal_pattern"):
        values = learning.compare(dimension)
        assert len(values) == 1
        assert values[0]["drafts"] == 1 and values[0]["sent"] == 0
    assert learning.overview()["pending_approval"] == 1
