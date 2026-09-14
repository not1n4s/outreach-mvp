"""Thin campaign/prospect transport boundary."""

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from outreach_mvp.campaigns.contract import CampaignRequest, Campaign, Prospect
from outreach_mvp.campaigns.store import CampaignError, CampaignNotFoundError, CampaignConflictError
from outreach_mvp.outreach.contract import ReviewDecision, SendRequest, OutreachDraft
from outreach_mvp.learning.service import OutcomeRequest


def register_campaign_routes(app, service):
    router = APIRouter(prefix="/v1")

    @router.get("/campaigns", response_model=list[Campaign])
    def campaigns():
        return service.store.list()

    @router.post("/campaigns", response_model=Campaign, status_code=201)
    def create_campaign(payload: CampaignRequest):
        return service.create(payload)

    @router.get("/campaigns/{campaign_id}", response_model=Campaign)
    def campaign(campaign_id: str):
        return service.store.get(campaign_id)

    @router.post("/campaigns/{campaign_id}/run", response_model=Campaign)
    def run(campaign_id: str):
        return service.run(campaign_id)

    @router.post("/campaigns/{campaign_id}/pause", response_model=Campaign)
    def pause(campaign_id: str):
        return service.pause(campaign_id)

    @router.get("/prospects", response_model=list[Prospect])
    def prospects(campaign_id: str | None = None):
        return service.store.prospects(campaign_id)

    @router.get("/prospects/{prospect_id}", response_model=Prospect)
    def prospect(prospect_id: str):
        return service.store.prospect(prospect_id)

    @router.get("/prospects/{prospect_id}/audit")
    def audit(prospect_id: str):
        service.store.prospect(prospect_id)
        return service.audit_store.latest(prospect_id)

    @router.get("/outreach", response_model=list[OutreachDraft])
    def drafts(campaign_id: str | None = None):
        return service.outreach.list(campaign_id)

    @router.get("/metrics/overview")
    def overview():
        return service.learning.overview()

    @router.get("/metrics/results")
    def results(campaign_id: str | None = None):
        return service.learning.metrics(campaign_id)

    @router.get("/metrics/compare")
    def compare(group_by: str = "campaign"):
        return service.learning.compare(group_by)

    @router.get("/outcomes")
    def outcomes(draft_id: str | None = None):
        return service.learning.outcomes(draft_id)

    @router.post("/outreach/{draft_id}/outcomes", status_code=201)
    def record_outcome(draft_id: str, payload: OutcomeRequest):
        return service.learning.record(draft_id, payload)

    @router.get("/outreach/{draft_id}", response_model=OutreachDraft)
    def draft(draft_id: str):
        return service.outreach.get(draft_id)

    @router.post("/outreach/{draft_id}/review", response_model=OutreachDraft)
    def review(draft_id: str, payload: ReviewDecision):
        return service.outreach.review(draft_id, payload)

    @router.get("/outreach/{draft_id}/export")
    def export(draft_id: str, part: int = 0):
        return Response(service.outreach.export(draft_id, part), media_type="message/rfc822",
                        headers={"Content-Disposition": 'attachment; filename="outreach.eml"'})

    @router.post("/outreach/{draft_id}/send", response_model=OutreachDraft)
    def send(draft_id: str, payload: SendRequest):
        return service.outreach.send(draft_id, payload)

    async def campaign_error(request: Request, exc: CampaignError):
        code = 404 if isinstance(exc, CampaignNotFoundError) else 409 if isinstance(exc, CampaignConflictError) else 500
        return JSONResponse(status_code=code, content={"error": {"code": "campaign_error", "message":
            "Record not found." if code == 404 else "Operation conflicts with current state." if code == 409 else "Campaign operation failed."}})

    app.add_exception_handler(CampaignError, campaign_error)
    app.include_router(router)
