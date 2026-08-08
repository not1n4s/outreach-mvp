from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import pytest

from outreach_mvp.database.connection import connection_scope
from outreach_mvp.database.migrations import apply_migrations
from outreach_mvp.database.repositories import (
    NicheRunStatus,
    get_latest_niche_pack,
    get_niche_run,
    get_project,
    list_evidence,
    save_niche_pack,
    update_niche_run_status,
)
from outreach_mvp.models.niche_pack import NicheKnowledgePack
from outreach_mvp.niche_intelligence.contract import (
    CompletedPackInconsistentError,
    CompletedPackMissingError,
    NicheIntelligenceRequest,
    NicheIntelligenceRunStatus,
    PersistenceIntegrityError,
    RunNotFoundError,
)
from outreach_mvp.niche_intelligence.service import (
    PersistedNicheIntelligenceService,
)
from test_niche_pack import pack_data


STARTED_AT = datetime(2026, 8, 9, 15, 0, tzinfo=timezone.utc)
COMPLETED_AT = datetime(2026, 8, 9, 15, 30, tzinfo=timezone.utc)


def id_sequence(*values: str) -> Callable[[], str]:
    iterator = iter(values)
    return lambda: next(iterator)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "outreach.db"


@pytest.fixture
def niche_request() -> NicheIntelligenceRequest:
    return NicheIntelligenceRequest(
        niche="HVAC contractors",
        geography="Ohio",
        available_services=["AI receptionist", "Lead follow-up automation"],
        campaign_constraints={"max_sources": 5, "manual_review": True},
    )


def service(
    db_path: Path,
    *,
    ids: tuple[str, str] = ("project_1", "run_1"),
) -> PersistedNicheIntelligenceService:
    return PersistedNicheIntelligenceService(
        db_path=db_path,
        id_generator=id_sequence(*ids),
        clock=lambda: STARTED_AT,
    )


def connection(db_path: Path):
    scope = connection_scope(db_path)
    conn = scope.__enter__()
    apply_migrations(conn)
    return _ManagedConnection(scope, conn)


class _ManagedConnection:
    def __init__(self, scope, conn) -> None:
        self._scope = scope
        self._conn = conn

    def __enter__(self):
        return self._conn

    def __exit__(self, exc_type, exc, traceback):
        return self._scope.__exit__(exc_type, exc, traceback)


def complete_run_with_pack(
    db_path: Path,
    *,
    run_id: str = "run_1",
    pack: NicheKnowledgePack | None = None,
) -> None:
    with connection(db_path) as conn:
        update_niche_run_status(
            conn,
            run_id=run_id,
            status=NicheRunStatus.COMPLETED,
            completed_at=COMPLETED_AT,
        )
        if pack is not None:
            save_niche_pack(
                conn,
                run_id=run_id,
                niche_pack=pack,
                created_at=COMPLETED_AT,
            )


def saved_project(db_path: Path, project_id: str = "project_1"):
    with connection(db_path) as conn:
        return get_project(conn, project_id)


def saved_run(db_path: Path, run_id: str = "run_1"):
    with connection(db_path) as conn:
        return get_niche_run(conn, run_id)


def test_start_creates_a_project(db_path: Path, niche_request: NicheIntelligenceRequest) -> None:
    service(db_path).start(niche_request)

    assert saved_project(db_path) is not None


def test_start_creates_a_pending_run(
    db_path: Path,
    niche_request: NicheIntelligenceRequest,
) -> None:
    run = service(db_path).start(niche_request)

    assert run.status == NicheIntelligenceRunStatus.PENDING
    assert saved_run(db_path) is not None


def test_request_niche_geography_and_services_persist_correctly(
    db_path: Path,
    niche_request: NicheIntelligenceRequest,
) -> None:
    service(db_path).start(niche_request)

    project = saved_project(db_path)
    assert project is not None
    assert project.niche == "HVAC contractors"
    assert project.geography == "Ohio"
    assert project.available_services == [
        "AI receptionist",
        "Lead follow-up automation",
    ]


def test_campaign_constraints_persist_correctly(
    db_path: Path,
    niche_request: NicheIntelligenceRequest,
) -> None:
    service(db_path).start(niche_request)

    project = saved_project(db_path)
    assert project is not None
    assert project.campaign_constraints == {"max_sources": 5, "manual_review": True}


def test_null_campaign_constraints_are_preserved(db_path: Path) -> None:
    service(db_path).start(
        NicheIntelligenceRequest(
            niche="HVAC contractors",
            geography="Ohio",
            available_services=["AI receptionist"],
        )
    )

    project = saved_project(db_path)
    assert project is not None
    assert project.campaign_constraints is None


def test_start_rolls_back_project_when_run_insert_fails(
    db_path: Path,
    niche_request: NicheIntelligenceRequest,
) -> None:
    service(db_path).start(niche_request)
    failing_service = service(db_path, ids=("project_2", "run_1"))

    with pytest.raises(PersistenceIntegrityError) as exc_info:
        failing_service.start(niche_request)

    assert exc_info.value.__cause__ is not None
    assert saved_project(db_path, "project_2") is None
    with connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id FROM niche_runs WHERE project_id = ?",
            ("project_2",),
        ).fetchall()
    assert rows == []


def test_start_does_not_generate_evidence(
    db_path: Path,
    niche_request: NicheIntelligenceRequest,
) -> None:
    service(db_path).start(niche_request)

    with connection(db_path) as conn:
        assert list_evidence(conn, "run_1") == []


def test_start_does_not_generate_a_niche_pack(
    db_path: Path,
    niche_request: NicheIntelligenceRequest,
) -> None:
    service(db_path).start(niche_request)

    with connection(db_path) as conn:
        assert get_latest_niche_pack(conn, "run_1") is None


def test_start_does_not_mark_the_run_completed(
    db_path: Path,
    niche_request: NicheIntelligenceRequest,
) -> None:
    run = service(db_path).start(niche_request)

    assert run.completed_at is None
    assert run.status == NicheIntelligenceRunStatus.PENDING


def test_get_run_returns_persisted_run(
    db_path: Path,
    niche_request: NicheIntelligenceRequest,
) -> None:
    service_instance = service(db_path)
    service_instance.start(niche_request)

    run = service_instance.get_run("run_1")

    assert run.run_id == "run_1"
    assert run.project_id == "project_1"


def test_unknown_run_raises_application_level_error(db_path: Path) -> None:
    with pytest.raises(RunNotFoundError):
        service(db_path).get_run("missing_run")


def test_invalid_persisted_run_contract_error_is_translated(
    db_path: Path,
    niche_request: NicheIntelligenceRequest,
) -> None:
    service_instance = service(db_path)
    service_instance.start(niche_request)
    with connection(db_path) as conn:
        update_niche_run_status(
            conn,
            run_id="run_1",
            status=NicheRunStatus.FAILED,
        )

    with pytest.raises(PersistenceIntegrityError) as exc_info:
        service_instance.get_run("run_1")

    assert exc_info.value.__cause__ is not None


def test_get_result_for_pending_run_returns_null_pack(
    db_path: Path,
    niche_request: NicheIntelligenceRequest,
) -> None:
    service_instance = service(db_path)
    service_instance.start(niche_request)

    result = service_instance.get_result("run_1")

    assert result.run.status == NicheIntelligenceRunStatus.PENDING
    assert result.pack is None


def test_completed_run_with_valid_persisted_pack_returns_result(
    db_path: Path,
    niche_request: NicheIntelligenceRequest,
) -> None:
    service_instance = service(db_path)
    service_instance.start(niche_request)
    expected_pack = NicheKnowledgePack.model_validate(pack_data())
    complete_run_with_pack(db_path, pack=expected_pack)

    result = service_instance.get_result("run_1")

    assert result.run.status == NicheIntelligenceRunStatus.COMPLETED
    assert result.pack == expected_pack


def test_completed_run_missing_pack_raises_integrity_error(
    db_path: Path,
    niche_request: NicheIntelligenceRequest,
) -> None:
    service_instance = service(db_path)
    service_instance.start(niche_request)
    complete_run_with_pack(db_path)

    with pytest.raises(CompletedPackMissingError):
        service_instance.get_result("run_1")


def test_corrupt_persisted_pack_error_is_translated(
    db_path: Path,
    niche_request: NicheIntelligenceRequest,
) -> None:
    service_instance = service(db_path)
    service_instance.start(niche_request)
    complete_run_with_pack(db_path, pack=NicheKnowledgePack.model_validate(pack_data()))
    with connection(db_path) as conn:
        conn.execute(
            "UPDATE niche_packs SET pack_json = ? WHERE run_id = ?",
            ('{"schema_version":"0.1"}', "run_1"),
        )
        conn.commit()

    with pytest.raises(PersistenceIntegrityError) as exc_info:
        service_instance.get_result("run_1")

    assert exc_info.value.__cause__ is not None


def test_completed_pack_with_mismatching_niche_fails(
    db_path: Path,
    niche_request: NicheIntelligenceRequest,
) -> None:
    service_instance = service(db_path)
    service_instance.start(niche_request)
    bad_pack = NicheKnowledgePack.model_validate(pack_data(niche="Dental clinics"))
    complete_run_with_pack(db_path, pack=bad_pack)

    with pytest.raises(CompletedPackInconsistentError):
        service_instance.get_result("run_1")


def test_completed_pack_with_mismatching_geography_fails(
    db_path: Path,
    niche_request: NicheIntelligenceRequest,
) -> None:
    service_instance = service(db_path)
    service_instance.start(niche_request)
    bad_pack = NicheKnowledgePack.model_validate(pack_data(geography="Florida"))
    complete_run_with_pack(db_path, pack=bad_pack)

    with pytest.raises(CompletedPackInconsistentError):
        service_instance.get_result("run_1")


def test_completed_pack_with_mismatching_available_services_fails(
    db_path: Path,
    niche_request: NicheIntelligenceRequest,
) -> None:
    service_instance = service(db_path)
    service_instance.start(niche_request)
    bad_pack = NicheKnowledgePack.model_validate(
        pack_data(available_services=["AI receptionist"])
    )
    complete_run_with_pack(db_path, pack=bad_pack)

    with pytest.raises(CompletedPackInconsistentError):
        service_instance.get_result("run_1")


def test_completed_pack_with_normalized_matching_services_passes(
    db_path: Path,
    niche_request: NicheIntelligenceRequest,
) -> None:
    service_instance = service(db_path)
    service_instance.start(niche_request)
    matching_pack = NicheKnowledgePack.model_validate(
        pack_data(
            available_services=[
                " lead follow-up automation ",
                "AI RECEPTIONIST",
            ]
        )
    )
    complete_run_with_pack(db_path, pack=matching_pack)

    result = service_instance.get_result("run_1")

    assert result.pack == matching_pack


def test_deterministic_ids_are_honored(
    db_path: Path,
    niche_request: NicheIntelligenceRequest,
) -> None:
    run = service(db_path, ids=("fixed_project", "fixed_run")).start(niche_request)

    assert run.project_id == "fixed_project"
    assert run.run_id == "fixed_run"


def test_deterministic_timestamp_is_honored(
    db_path: Path,
    niche_request: NicheIntelligenceRequest,
) -> None:
    run = service(db_path).start(niche_request)

    assert run.started_at == STARTED_AT
    project = saved_project(db_path)
    assert project is not None
    assert project.created_at == STARTED_AT
