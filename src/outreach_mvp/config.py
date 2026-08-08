"""Environment-based configuration for OUTREACH MVP."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Mapping


DEFAULT_OUTREACH_ENV = "development"
DEFAULT_DB_PATH = "data/outreach.db"
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_API_HOST = "127.0.0.1"
DEFAULT_API_PORT = 8000
DEFAULT_SEARXNG_URL = "http://127.0.0.1:8888"


@dataclass(frozen=True)
class Settings:
    outreach_env: str
    db_path: str
    log_level: str
    api_host: str
    api_port: int
    searxng_url: str = DEFAULT_SEARXNG_URL


def load_config(environ: Mapping[str, str] | None = None) -> Settings:
    """Load application settings from environment variables."""

    source = os.environ if environ is None else environ
    api_port_value = source.get("OUTREACH_API_PORT", str(DEFAULT_API_PORT))

    try:
        api_port = int(api_port_value)
    except ValueError as exc:
        raise ValueError("OUTREACH_API_PORT must be an integer") from exc

    return Settings(
        outreach_env=source.get("OUTREACH_ENV", DEFAULT_OUTREACH_ENV),
        db_path=source.get("OUTREACH_DB_PATH", DEFAULT_DB_PATH),
        log_level=source.get("OUTREACH_LOG_LEVEL", DEFAULT_LOG_LEVEL),
        api_host=source.get("OUTREACH_API_HOST", DEFAULT_API_HOST),
        api_port=api_port,
        searxng_url=source.get("OUTREACH_SEARXNG_URL", DEFAULT_SEARXNG_URL),
    )
