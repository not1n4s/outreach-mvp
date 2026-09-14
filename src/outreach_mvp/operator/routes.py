"""Static local console and small operational API adapters."""

from pathlib import Path
from urllib.parse import urlsplit

import httpx
from fastapi import Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import AwareDatetime

from outreach_mvp.campaigns.contract import StrictModel, utc_now
from outreach_mvp.campaigns.store import CampaignConflictError

ASSETS = Path(__file__).parent / "static"


class ScheduleRequest(StrictModel):
    auto_run: bool
    next_run_at: AwareDatetime | None = None


def register_operator(app, service, settings):
    app.mount("/operator/assets", StaticFiles(directory=ASSETS), name="operator-assets")
    app.state.last_scheduler_tick = None

    @app.middleware("http")
    async def local_browser_boundary(request: Request, call_next):
        origin = request.headers.get("origin")
        if request.method not in {"GET", "HEAD", "OPTIONS"} and origin:
            if urlsplit(origin).netloc != request.headers.get("host") or urlsplit(origin).scheme not in {"http", "https"}:
                return JSONResponse(status_code=403, content={"error": {"code": "foreign_origin", "message": "Cross-origin mutation is not allowed."}})
        response = await call_next(request)
        if request.url.path.startswith("/operator"):
            response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'"
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/operator", include_in_schema=False)
    @app.get("/operator/{view:path}", include_in_schema=False)
    def operator(view: str = "overview"):
        return FileResponse(ASSETS / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/v1/automation")
    def automation():
        return {"last_tick": app.state.last_scheduler_tick, "campaigns": service.store.list(), "scheduler": "n8n"}

    @app.post("/v1/campaigns/{campaign_id}/schedule")
    def schedule(campaign_id: str, payload: ScheduleRequest):
        campaign = service.store.get(campaign_id)
        if campaign.state != "pending":
            raise CampaignConflictError("Only pending campaigns can be scheduled")
        campaign.auto_run, campaign.next_run_at = payload.auto_run, payload.next_run_at
        return service.store.save(campaign)

    @app.post("/v1/automation/tick")
    def tick():
        now = utc_now()
        app.state.last_scheduler_tick = now.isoformat()
        for campaign in reversed(service.store.list()):
            if campaign.auto_run and campaign.state == "pending" and (campaign.next_run_at is None or campaign.next_run_at <= now):
                try:
                    return {"campaign": service.run(campaign.id)}
                except CampaignConflictError:
                    return {"status": "busy"}
        return {"status": "idle"}

    @app.get("/v1/system/health")
    def system_health():
        checks = [{"name": "FastAPI", "status": "ready", "detail": "Local HTTP service"}]
        with service.store.connection() as conn:
            conn.execute("SELECT 1").fetchone()
        checks.append({"name": "SQLite", "status": "ready", "detail": "Database connection verified"})
        for name, url in [("Ollama", settings.ollama_url.rstrip("/") + "/api/tags"),
                          ("SearXNG", settings.searxng_url.rstrip("/") + "/"),
                          ("n8n", settings.n8n_url.rstrip("/") + "/healthz")]:
            try:
                with httpx.Client(timeout=2, follow_redirects=False) as client:
                    response = client.get(url)
                    response.raise_for_status()
                    detail = "Responding"
                    if name == "Ollama":
                        payload = response.json()
                        if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
                            raise ValueError("Invalid model inventory")
                        names = [m.get("name") for m in payload["models"] if isinstance(m, dict)]
                        detail = "Model available" if settings.evidence_model in names else "Configured model not listed"
                status = "ready" if detail != "Configured model not listed" else "attention"
            except (httpx.HTTPError, ValueError):
                status, detail = "offline", "Unavailable"
            checks.append({"name": name, "status": status, "detail": detail})
        return {"checked_at": utc_now(), "checks": checks, "model": settings.evidence_model,
                "sending_enabled": bool(service.outreach.sender.ready), "scheduler_last_tick": app.state.last_scheduler_tick,
                "issues": [{"campaign": c.request.name, "stage": c.stage, "issues": c.issues} for c in service.store.list() if c.issues]}
