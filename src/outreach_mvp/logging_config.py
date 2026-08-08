"""Logging setup for OUTREACH MVP."""

from __future__ import annotations

import logging
import sys


_HANDLER_MARKER = "_outreach_mvp_handler"


def configure_logging(
    level: str | int = "INFO",
    logger_name: str = "outreach_mvp",
) -> logging.Logger:
    """Configure package logging without accumulating duplicate handlers."""

    logger = logging.getLogger(logger_name)
    resolved_level = _resolve_level(level)
    logger.setLevel(resolved_level)
    logger.propagate = False

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s [%(name)s] %(message)s"
    )

    handler = _find_configured_handler(logger)
    if handler is None:
        handler = logging.StreamHandler(sys.stderr)
        setattr(handler, _HANDLER_MARKER, True)
        logger.addHandler(handler)

    handler.setLevel(resolved_level)
    handler.setFormatter(formatter)
    return logger


def _find_configured_handler(logger: logging.Logger) -> logging.Handler | None:
    for handler in logger.handlers:
        if getattr(handler, _HANDLER_MARKER, False):
            return handler
    return None


def _resolve_level(level: str | int) -> int:
    if isinstance(level, int):
        return level

    resolved = logging.getLevelName(level.upper())
    if isinstance(resolved, int):
        return resolved

    raise ValueError(f"Unknown log level: {level}")
