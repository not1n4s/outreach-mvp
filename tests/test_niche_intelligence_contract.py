from __future__ import annotations

from datetime import datetime, timezone

from pydantic import ValidationError
import pytest

from outreach_mvp.models.niche_pack import NicheKnowledgePack
from outreach_mvp.niche_intelligence.contract import (
    NicheIntelligenceRequest,
    NicheIntelligenceResult,
    NicheIntelligenceRun,
    NicheIntelligenceRunStatus,
)
from test_niche_pack import pack_data


STARTED_AT = datetime(2026, 8, 9, 14, 0, tzinfo=timezone.utc)
COMPLETED_AT = datetime(2026, 8, 9, 14, 30, tzinfo=timezone.utc)


def request_data(**overrides: object) -> dict:
    data = {
        "niche": "HVAC contractors",
        "geography": "Ohio",
        "available_services": ["AI receptionist", "Lead follow-up automation"],
        "campaign_constraints": {"max_sources": 5, "manual_review": True},
    }
    data.update(overrides)
    return data


def run_data(**overrides: object) -> dict:
    data = {
        "run_id": "run_1",
        "project_id": "project_1",
        "status": "pending",
        "started_at": STARTED_AT,
        "completed_at": None,
        "error_message": None,
    }
    data.update(overrides)
    return data


def pack() -> NicheKnowledgePack:
    return NicheKnowledgePack.model_validate(pack_data())


def assert_request_invalid(**overrides: object) -> None:
    with pytest.raises(ValidationError):
        NicheIntelligenceRequest.model_validate(request_data(**overrides))


def assert_run_invalid(**overrides: object) -> None:
    with pytest.raises(ValidationError):
        NicheIntelligenceRun.model_validate(run_data(**overrides))


def test_valid_request_passes() -> None:
    request = NicheIntelligenceRequest.model_validate(request_data())

    assert request.niche == "HVAC contractors"


def test_blank_niche_fails() -> None:
    assert_request_invalid(niche=" ")


def test_blank_geography_fails() -> None:
    assert_request_invalid(geography=" ")


def test_empty_available_services_fails() -> None:
    assert_request_invalid(available_services=[])


def test_blank_service_fails() -> None:
    assert_request_invalid(available_services=["AI receptionist", " "])


def test_duplicate_normalized_services_fail() -> None:
    assert_request_invalid(available_services=["AI Receptionist", " ai  receptionist "])


def test_json_compatible_campaign_constraints_pass() -> None:
    request = NicheIntelligenceRequest.model_validate(
        request_data(
            campaign_constraints={
                "limits": {"max_sources": 5},
                "channels": ["email", "phone"],
                "manual_review": True,
                "budget": None,
            }
        )
    )

    assert request.campaign_constraints is not None


def test_non_json_compatible_campaign_constraints_fail() -> None:
    assert_request_invalid(campaign_constraints={"generated_at": STARTED_AT})


def test_unknown_request_fields_fail() -> None:
    with pytest.raises(ValidationError):
        NicheIntelligenceRequest.model_validate(
            request_data(project_id="project_1")
        )


def test_valid_pending_run_passes() -> None:
    run = NicheIntelligenceRun.model_validate(run_data())

    assert run.status == NicheIntelligenceRunStatus.PENDING


def test_pending_with_completed_at_fails() -> None:
    assert_run_invalid(completed_at=COMPLETED_AT)


def test_pending_with_error_message_fails() -> None:
    assert_run_invalid(error_message="not yet")


def test_valid_running_run_passes() -> None:
    run = NicheIntelligenceRun.model_validate(run_data(status="running"))

    assert run.status == NicheIntelligenceRunStatus.RUNNING


def test_valid_completed_run_passes() -> None:
    run = NicheIntelligenceRun.model_validate(
        run_data(status="completed", completed_at=COMPLETED_AT)
    )

    assert run.completed_at == COMPLETED_AT


def test_completed_without_completed_at_fails() -> None:
    assert_run_invalid(status="completed")


def test_completed_with_error_message_fails() -> None:
    assert_run_invalid(
        status="completed",
        completed_at=COMPLETED_AT,
        error_message="unexpected",
    )


def test_valid_failed_run_passes() -> None:
    run = NicheIntelligenceRun.model_validate(
        run_data(status="failed", error_message="Synthetic failure")
    )

    assert run.error_message == "Synthetic failure"


def test_failed_without_error_message_fails() -> None:
    assert_run_invalid(status="failed")


def test_failed_with_completed_at_fails() -> None:
    assert_run_invalid(
        status="failed",
        completed_at=COMPLETED_AT,
        error_message="Synthetic failure",
    )


def test_completed_result_with_pack_passes() -> None:
    run = NicheIntelligenceRun.model_validate(
        run_data(status="completed", completed_at=COMPLETED_AT)
    )
    result = NicheIntelligenceResult(run=run, pack=pack())

    assert result.pack is not None


def test_completed_result_without_pack_fails() -> None:
    run = NicheIntelligenceRun.model_validate(
        run_data(status="completed", completed_at=COMPLETED_AT)
    )

    with pytest.raises(ValidationError):
        NicheIntelligenceResult(run=run, pack=None)


def test_pending_result_with_pack_fails() -> None:
    run = NicheIntelligenceRun.model_validate(run_data())

    with pytest.raises(ValidationError):
        NicheIntelligenceResult(run=run, pack=pack())


def test_running_result_with_pack_fails() -> None:
    run = NicheIntelligenceRun.model_validate(run_data(status="running"))

    with pytest.raises(ValidationError):
        NicheIntelligenceResult(run=run, pack=pack())


def test_failed_result_with_pack_fails() -> None:
    run = NicheIntelligenceRun.model_validate(
        run_data(status="failed", error_message="Synthetic failure")
    )

    with pytest.raises(ValidationError):
        NicheIntelligenceResult(run=run, pack=pack())


def test_non_completed_result_with_null_pack_passes() -> None:
    run = NicheIntelligenceRun.model_validate(run_data(status="running"))
    result = NicheIntelligenceResult(run=run, pack=None)

    assert result.pack is None
