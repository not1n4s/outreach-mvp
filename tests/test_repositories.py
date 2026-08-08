from __future__ import annotations

from datetime import datetime, timezone
import sqlite3

from pydantic import ValidationError
import pytest

from outreach_mvp.database.connection import connection_scope
from outreach_mvp.database.migrations import apply_migrations
from outreach_mvp.database.repositories import (
    CorruptDataError,
    NicheRunStatus,
    NotFoundError,
    create_niche_run,
    create_project,
    get_latest_niche_pack,
    get_niche_run,
    get_project,
    list_evidence,
    save_evidence,
    save_niche_pack,
    update_niche_run_status,
)
from outreach_mvp.models.evidence import EvidenceClassification
from outreach_mvp.models.niche_pack import NicheKnowledgePack
from test_niche_pack import evidence_record, inference_evidence_record, pack_data


CREATED_AT = datetime(2026, 8, 9, 12, 0, tzinfo=timezone.utc)
UPDATED_AT = datetime(2026, 8, 9, 12, 5, tzinfo=timezone.utc)
STARTED_AT = datetime(2026, 8, 9, 12, 10, tzinfo=timezone.utc)
COMPLETED_AT = datetime(2026, 8, 9, 12, 30, tzinfo=timezone.utc)


@pytest.fixture
def connection(tmp_path):
    with connection_scope(tmp_path / "outreach.db") as conn:
        apply_migrations(conn)
        yield conn


def seed_project(connection, project_id: str = "project_1"):
    return create_project(
        connection,
        project_id=project_id,
        niche="HVAC contractors",
        geography="Ohio",
        available_services=["AI receptionist", "Lead follow-up automation"],
        campaign_constraints={"max_sources": 5, "manual_review": True},
        created_at=CREATED_AT,
        updated_at=UPDATED_AT,
    )


def seed_run(connection, run_id: str = "run_1", project_id: str = "project_1"):
    if get_project(connection, project_id) is None:
        seed_project(connection, project_id)
    return create_niche_run(
        connection,
        run_id=run_id,
        project_id=project_id,
        status=NicheRunStatus.PENDING,
        schema_version="0.1",
        started_at=STARTED_AT,
    )


def test_create_and_retrieve_project(connection) -> None:
    created = seed_project(connection)
    retrieved = get_project(connection, "project_1")

    assert retrieved == created


def test_available_services_round_trip_correctly(connection) -> None:
    seed_project(connection)

    retrieved = get_project(connection, "project_1")

    assert retrieved is not None
    assert retrieved.available_services == [
        "AI receptionist",
        "Lead follow-up automation",
    ]


def test_campaign_constraints_round_trip_correctly(connection) -> None:
    seed_project(connection)

    retrieved = get_project(connection, "project_1")

    assert retrieved is not None
    assert retrieved.campaign_constraints == {
        "max_sources": 5,
        "manual_review": True,
    }


def test_nonexistent_project_returns_none(connection) -> None:
    assert get_project(connection, "missing") is None


def test_create_and_retrieve_niche_run(connection) -> None:
    seed_project(connection)
    created = seed_run(connection)
    retrieved = get_niche_run(connection, "run_1")

    assert retrieved == created


def test_nonexistent_project_foreign_key_relationship_fails(connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        create_niche_run(
            connection,
            run_id="run_missing_project",
            project_id="missing_project",
            schema_version="0.1",
            started_at=STARTED_AT,
        )


def test_update_run_status_works(connection) -> None:
    seed_run(connection)

    updated = update_niche_run_status(
        connection,
        run_id="run_1",
        status=NicheRunStatus.COMPLETED,
        completed_at=COMPLETED_AT,
    )

    assert updated.status == NicheRunStatus.COMPLETED
    assert updated.completed_at == COMPLETED_AT


def test_updating_unknown_run_fails(connection) -> None:
    with pytest.raises(NotFoundError):
        update_niche_run_status(
            connection,
            run_id="missing_run",
            status=NicheRunStatus.RUNNING,
        )


def test_completed_run_requires_completed_at(connection) -> None:
    seed_run(connection)

    with pytest.raises(ValueError, match="completed niche run requires completed_at"):
        update_niche_run_status(
            connection,
            run_id="run_1",
            status=NicheRunStatus.COMPLETED,
        )


def test_failed_status_preserves_error_message(connection) -> None:
    seed_run(connection)

    updated = update_niche_run_status(
        connection,
        run_id="run_1",
        status=NicheRunStatus.FAILED,
        error_message="Synthetic failure",
    )

    assert updated.status == NicheRunStatus.FAILED
    assert updated.error_message == "Synthetic failure"


def test_pending_and_running_status_do_not_invent_completed_at(connection) -> None:
    seed_run(connection)

    updated = update_niche_run_status(
        connection,
        run_id="run_1",
        status=NicheRunStatus.RUNNING,
    )

    assert updated.status == NicheRunStatus.RUNNING
    assert updated.completed_at is None


def test_valid_fact_saves_and_loads(connection) -> None:
    seed_run(connection)
    fact = evidence_record("ev_fact_1", "Synthetic fact")

    save_evidence(connection, run_id="run_1", evidence_record=fact, created_at=CREATED_AT)

    records = list_evidence(connection, "run_1")
    assert len(records) == 1
    assert records[0].classification == EvidenceClassification.FACT


def test_valid_inference_saves_and_loads(connection) -> None:
    seed_run(connection)
    inference = inference_evidence_record("ev_inference_1", ["ev_fact_1"])

    save_evidence(
        connection,
        run_id="run_1",
        evidence_record=inference,
        created_at=CREATED_AT,
    )

    records = list_evidence(connection, "run_1")
    assert len(records) == 1
    assert records[0].classification == EvidenceClassification.INFERENCE


def test_duplicate_evidence_id_in_same_run_fails(connection) -> None:
    seed_run(connection)
    fact = evidence_record("ev_fact_1", "Synthetic fact")
    save_evidence(connection, run_id="run_1", evidence_record=fact, created_at=CREATED_AT)

    with pytest.raises(sqlite3.IntegrityError):
        save_evidence(
            connection,
            run_id="run_1",
            evidence_record=fact,
            created_at=UPDATED_AT,
        )


def test_same_evidence_id_in_different_runs_succeeds(connection) -> None:
    seed_run(connection, "run_1")
    seed_run(connection, "run_2")
    fact = evidence_record("ev_fact_1", "Synthetic fact")

    save_evidence(connection, run_id="run_1", evidence_record=fact, created_at=CREATED_AT)
    save_evidence(connection, run_id="run_2", evidence_record=fact, created_at=CREATED_AT)

    assert len(list_evidence(connection, "run_1")) == 1
    assert len(list_evidence(connection, "run_2")) == 1


def test_saving_evidence_to_nonexistent_run_fails(connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        save_evidence(
            connection,
            run_id="missing_run",
            evidence_record=evidence_record("ev_fact_1", "Synthetic fact"),
            created_at=CREATED_AT,
        )


def test_list_evidence_returns_validated_evidence_records(connection) -> None:
    seed_run(connection)
    save_evidence(
        connection,
        run_id="run_1",
        evidence_record=evidence_record("ev_fact_1", "Synthetic fact"),
        created_at=CREATED_AT,
    )

    [record] = list_evidence(connection, "run_1")

    assert record.id == "ev_fact_1"


def test_valid_pack_saves_and_retrieves(connection) -> None:
    seed_run(connection)
    pack = NicheKnowledgePack.model_validate(pack_data())

    snapshot_id = save_niche_pack(connection, run_id="run_1", niche_pack=pack)
    retrieved = get_latest_niche_pack(connection, "run_1")

    assert snapshot_id == 1
    assert retrieved == pack


def test_latest_pack_retrieval_works_with_multiple_snapshots(connection) -> None:
    seed_run(connection)
    first_pack = NicheKnowledgePack.model_validate(pack_data(confidence=0.7))
    second_pack = NicheKnowledgePack.model_validate(pack_data(confidence=0.8))

    save_niche_pack(connection, run_id="run_1", niche_pack=first_pack)
    save_niche_pack(connection, run_id="run_1", niche_pack=second_pack)

    retrieved = get_latest_niche_pack(connection, "run_1")
    assert retrieved is not None
    assert retrieved.confidence == 0.8


def test_saving_pack_to_nonexistent_run_fails(connection) -> None:
    pack = NicheKnowledgePack.model_validate(pack_data())

    with pytest.raises(sqlite3.IntegrityError):
        save_niche_pack(connection, run_id="missing_run", niche_pack=pack)


def test_retrieved_pack_is_validated_niche_knowledge_pack(connection) -> None:
    seed_run(connection)
    save_niche_pack(
        connection,
        run_id="run_1",
        niche_pack=NicheKnowledgePack.model_validate(pack_data()),
    )

    retrieved = get_latest_niche_pack(connection, "run_1")

    assert isinstance(retrieved, NicheKnowledgePack)


def test_corrupted_evidence_json_fails_on_load(connection) -> None:
    seed_run(connection)
    save_evidence(
        connection,
        run_id="run_1",
        evidence_record=evidence_record("ev_fact_1", "Synthetic fact"),
        created_at=CREATED_AT,
    )
    connection.execute(
        """
        UPDATE evidence_records
        SET record_json = ?
        WHERE run_id = ? AND id = ?
        """,
        ('{"id":"ev_fact_1"}', "run_1", "ev_fact_1"),
    )
    connection.commit()

    with pytest.raises(CorruptDataError):
        list_evidence(connection, "run_1")


def test_corrupted_niche_pack_json_fails_on_load(connection) -> None:
    seed_run(connection)
    save_niche_pack(
        connection,
        run_id="run_1",
        niche_pack=NicheKnowledgePack.model_validate(pack_data()),
    )
    connection.execute(
        "UPDATE niche_packs SET pack_json = ? WHERE run_id = ?",
        ('{"schema_version":"0.1"}', "run_1"),
    )
    connection.commit()

    with pytest.raises(CorruptDataError):
        get_latest_niche_pack(connection, "run_1")


def test_invalid_pack_is_rejected_before_save(connection) -> None:
    seed_run(connection)
    data = pack_data()
    data["source_evidence"] = []

    with pytest.raises(ValidationError):
        NicheKnowledgePack.model_validate(data)
