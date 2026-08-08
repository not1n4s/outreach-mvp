"""HTTP error mapping for application-level exceptions."""

from __future__ import annotations

import logging
from typing import Callable

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from outreach_mvp.niche_intelligence.contract import (
    CompletedPackInconsistentError,
    CompletedPackMissingError,
    PersistenceIntegrityError,
    RunNotFoundError,
)


LOGGER = logging.getLogger("outreach_mvp.api")


class ErrorDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    message: str


class ErrorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    error: ErrorDetail


def register_exception_handlers(app: FastAPI) -> None:
    app.add_exception_handler(
        RunNotFoundError,
        _handler(
            status_code=status.HTTP_404_NOT_FOUND,
            code="run_not_found",
            message="Run not found.",
            log_level=logging.INFO,
        ),
    )
    app.add_exception_handler(
        CompletedPackMissingError,
        _handler(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="completed_pack_missing",
            message="Completed run is missing its Niche Knowledge Pack.",
        ),
    )
    app.add_exception_handler(
        CompletedPackInconsistentError,
        _handler(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="completed_pack_inconsistent",
            message="Completed pack is inconsistent with the original project request.",
        ),
    )
    app.add_exception_handler(
        PersistenceIntegrityError,
        _handler(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="persistence_integrity_error",
            message="A persistence integrity problem occurred.",
        ),
    )


def _handler(
    *,
    status_code: int,
    code: str,
    message: str,
    log_level: int = logging.ERROR,
) -> Callable[[Request, Exception], JSONResponse]:
    async def handle(request: Request, exc: Exception) -> JSONResponse:
        LOGGER.log(
            log_level,
            "Application error while handling %s %s: %s",
            request.method,
            request.url.path,
            exc.__class__.__name__,
            exc_info=log_level >= logging.ERROR,
        )
        return JSONResponse(
            status_code=status_code,
            content=ErrorResponse(
                error=ErrorDetail(code=code, message=message)
            ).model_dump(),
        )

    return handle
