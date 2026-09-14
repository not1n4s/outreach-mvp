"""FastAPI application factory for the local n8n HTTP boundary."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from typing import AsyncIterator

from fastapi import Depends, FastAPI, Request, status

from outreach_mvp.api.errors import ErrorResponse, register_exception_handlers
from outreach_mvp.config import Settings, load_config
from outreach_mvp.database.connection import connection_scope
from outreach_mvp.database.migrations import apply_migrations
from outreach_mvp.logging_config import configure_logging
from outreach_mvp.niche_intelligence.contract import (
    NicheIntelligenceRequest,
    NicheIntelligenceResult,
    NicheIntelligenceRun,
    PersistenceIntegrityError,
)
from outreach_mvp.niche_intelligence.bootstrap import build_default_niche_intelligence_pipeline
from outreach_mvp.niche_intelligence.pipeline import NicheIntelligencePipeline
from outreach_mvp.niche_intelligence.service import (
    NicheIntelligenceService,
    PersistedNicheIntelligenceService,
)


LOGGER = logging.getLogger("outreach_mvp.api")


def create_app(
    *,
    service: NicheIntelligenceService | None = None,
    pipeline: NicheIntelligencePipeline | None = None,
    campaign_service=None,
    settings: Settings | None = None,
) -> FastAPI:
    """Create the HTTP adapter without touching SQLite at import time."""

    resolved_settings = settings or load_config()
    configured_service = service or PersistedNicheIntelligenceService(
        db_path=resolved_settings.db_path
    )
    configured_pipeline = pipeline
    if configured_pipeline is None and service is None:
        configured_pipeline = build_default_niche_intelligence_pipeline(
            settings=resolved_settings
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(resolved_settings.log_level)
        LOGGER.info(
            "Starting OUTREACH MVP API on %s:%s",
            resolved_settings.api_host,
            resolved_settings.api_port,
        )
        if service is None:
            with connection_scope(resolved_settings.db_path) as connection:
                schema_version = apply_migrations(connection)
            LOGGER.info("SQLite schema ready at version %s", schema_version)
        yield

    app = FastAPI(
        title="OUTREACH MVP",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.niche_intelligence_service = configured_service
    app.state.niche_intelligence_pipeline = configured_pipeline
    register_exception_handlers(app)
    if campaign_service is None and service is None:
        from outreach_mvp.campaigns.store import CampaignStore
        from outreach_mvp.campaigns.service import CampaignService
        from outreach_mvp.discovery.service import SequentialBusinessDiscovery
        from outreach_mvp.research.searxng import SearXNGSearchProvider
        from outreach_mvp.research.fetcher import HttpPageFetcher
        campaign_service = CampaignService(
            store=CampaignStore(resolved_settings.db_path), niche_service=configured_service,
            niche_pipeline=configured_pipeline,
            discovery=SequentialBusinessDiscovery(search=SearXNGSearchProvider(base_url=resolved_settings.searxng_url), fetcher=HttpPageFetcher()),
        )
    app.state.campaign_service = campaign_service
    if campaign_service is not None:
        from outreach_mvp.api.campaigns import register_campaign_routes
        register_campaign_routes(app, campaign_service)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(
        "/v1/niche-intelligence/runs",
        response_model=NicheIntelligenceRun,
        status_code=status.HTTP_202_ACCEPTED,
        responses={500: {"model": ErrorResponse}},
    )
    def start_niche_intelligence_run(
        request: NicheIntelligenceRequest,
        niche_service: NicheIntelligenceService = Depends(_get_service),
    ) -> NicheIntelligenceRun:
        return niche_service.start(request)

    @app.get(
        "/v1/niche-intelligence/runs/{run_id}",
        response_model=NicheIntelligenceRun,
        responses={404: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    )
    def get_niche_intelligence_run(
        run_id: str,
        niche_service: NicheIntelligenceService = Depends(_get_service),
    ) -> NicheIntelligenceRun:
        return niche_service.get_run(run_id)

    @app.get(
        "/v1/niche-intelligence/runs/{run_id}/result",
        response_model=NicheIntelligenceResult,
        responses={404: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    )
    def get_niche_intelligence_result(
        run_id: str,
        niche_service: NicheIntelligenceService = Depends(_get_service),
    ) -> NicheIntelligenceResult:
        return niche_service.get_result(run_id)

    @app.post(
        "/v1/niche-intelligence/runs/{run_id}/execute",
        response_model=NicheIntelligenceResult,
        responses={
            404: {"model": ErrorResponse},
            409: {"model": ErrorResponse},
            500: {"model": ErrorResponse},
        },
    )
    def execute_niche_intelligence_run(
        run_id: str,
        niche_pipeline: NicheIntelligencePipeline = Depends(_get_pipeline),
    ) -> NicheIntelligenceResult:
        return niche_pipeline.execute(run_id)

    return app


def _get_service(request: Request) -> NicheIntelligenceService:
    return request.app.state.niche_intelligence_service


def _get_pipeline(request: Request) -> NicheIntelligencePipeline:
    pipeline = request.app.state.niche_intelligence_pipeline
    if pipeline is None:
        raise PersistenceIntegrityError("Niche Intelligence pipeline is not configured")
    return pipeline


app = create_app()
