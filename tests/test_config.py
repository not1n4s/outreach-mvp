import logging

import pytest

from outreach_mvp.config import load_config
from outreach_mvp.logging_config import configure_logging


def test_config_defaults() -> None:
    settings = load_config({})

    assert settings.outreach_env == "development"
    assert settings.db_path == "data/outreach.db"
    assert settings.log_level == "INFO"
    assert settings.api_host == "127.0.0.1"
    assert settings.api_port == 8000
    assert settings.searxng_url == "http://127.0.0.1:8888"
    assert settings.ollama_url == "http://127.0.0.1:11434"
    assert settings.evidence_model == "qwen3.5:4b"


def test_environment_overrides_defaults() -> None:
    settings = load_config(
        {
            "OUTREACH_ENV": "test",
            "OUTREACH_DB_PATH": "data/test.db",
            "OUTREACH_LOG_LEVEL": "DEBUG",
            "OUTREACH_API_HOST": "0.0.0.0",
            "OUTREACH_API_PORT": "9001",
            "OUTREACH_SEARXNG_URL": "http://searxng.local:8888",
            "OUTREACH_OLLAMA_URL": "http://ollama.local:11434",
            "OUTREACH_EVIDENCE_MODEL": "local-model:latest",
        }
    )

    assert settings.outreach_env == "test"
    assert settings.db_path == "data/test.db"
    assert settings.log_level == "DEBUG"
    assert settings.api_host == "0.0.0.0"
    assert settings.api_port == 9001
    assert settings.searxng_url == "http://searxng.local:8888"
    assert settings.ollama_url == "http://ollama.local:11434"
    assert settings.evidence_model == "local-model:latest"


def test_api_port_is_parsed_as_integer() -> None:
    settings = load_config({"OUTREACH_API_PORT": "8123"})

    assert settings.api_port == 8123
    assert isinstance(settings.api_port, int)


def test_invalid_api_port_raises_value_error() -> None:
    with pytest.raises(ValueError, match="OUTREACH_API_PORT must be an integer"):
        load_config({"OUTREACH_API_PORT": "not-a-port"})


def test_logging_configuration_is_idempotent() -> None:
    logger_name = "outreach_mvp.tests.idempotent"
    logger = logging.getLogger(logger_name)
    logger.handlers.clear()

    configure_logging(level="INFO", logger_name=logger_name)
    configure_logging(level="DEBUG", logger_name=logger_name)

    assert len(logger.handlers) == 1
    assert logger.level == logging.DEBUG
    assert logger.handlers[0].level == logging.DEBUG
