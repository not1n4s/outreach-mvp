"""Thin campaign/prospect transport boundary."""

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from outreach_mvp.campaigns.contract import CampaignRequest, Campaign, Prospect
from outreach_mvp.campaigns.store import CampaignError, CampaignNotFoundError, CampaignConflictError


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

    async def campaign_error(request: Request, exc: CampaignError):
        code = 404 if isinstance(exc, CampaignNotFoundError) else 409 if isinstance(exc, CampaignConflictError) else 500
        return JSONResponse(status_code=code, content={"error": {"code": "campaign_error", "message":
            "Record not found." if code == 404 else "Operation conflicts with current state." if code == 409 else "Campaign operation failed."}})

    app.add_exception_handler(CampaignError, campaign_error)
    app.include_router(router)
