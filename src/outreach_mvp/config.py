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
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_EVIDENCE_MODEL = "qwen3.5:4b"


@dataclass(frozen=True)
class Settings:
    outreach_env: str
    db_path: str
    log_level: str
    api_host: str
    api_port: int
    searxng_url: str = DEFAULT_SEARXNG_URL
    ollama_url: str = DEFAULT_OLLAMA_URL
    evidence_model: str = DEFAULT_EVIDENCE_MODEL
    n8n_url: str = "http://127.0.0.1:5678"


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
        ollama_url=source.get("OUTREACH_OLLAMA_URL", DEFAULT_OLLAMA_URL),
        evidence_model=source.get("OUTREACH_EVIDENCE_MODEL", DEFAULT_EVIDENCE_MODEL),
        n8n_url=source.get("OUTREACH_N8N_URL", "http://127.0.0.1:5678"),
    )
