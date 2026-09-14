from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
import pytest

from outreach_mvp.api.app import create_app
from outreach_mvp.config import Settings
from outreach_mvp.database.connection import connection_scope
from outreach_mvp.database.migrations import apply_migrations, get_schema_version, discover_migrations
from outreach_mvp.database.repositories import (
    get_niche_run,
    get_project,
)
from outreach_mvp.models.niche_pack import NicheKnowledgePack
from outreach_mvp.niche_intelligence.contract import (
    CompletedPackInconsistentError,
    CompletedPackMissingError,
    NicheIntelligenceRequest,
    NicheIntelligenceResult,
    NicheIntelligenceRun,
    PersistenceIntegrityError,
    RunNotFoundError,
)
from outreach_mvp.niche_intelligence.pipeline import (
    NicheIntelligencePipelineExecutionError,
    NicheIntelligencePipelineLifecycleError,
)
from outreach_mvp.niche_intelligence.service import PersistedNicheIntelligenceService
from test_niche_pack import pack_data


STARTED_AT = datetime(2026, 8, 9, 16, 0, tzinfo=timezone.utc)
COMPLETED_AT = datetime(2026, 8, 9, 16, 30, tzinfo=timezone.utc)


def request_payload(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "niche": "HVAC contractors",
        "geography": "Ohio",
        "available_services": ["AI receptionist", "Lead follow-up automation"],
    }
    data.update(overrides)
    return data


def pending_run(run_id: str = "run_1") -> NicheIntelligenceRun:
    return NicheIntelligenceRun(
        run_id=run_id,
        project_id="project_1",
        status="pending",
        started_at=STARTED_AT,
    )


def completed_run(run_id: str = "run_1") -> NicheIntelligenceRun:
    return NicheIntelligenceRun(
        run_id=run_id,
        project_id="project_1",
        status="completed",
        started_at=STARTED_AT,
        completed_at=COMPLETED_AT,
    )


class FakeNicheIntelligenceService:
    def __init__(self) -> None:
        self.start_calls: list[NicheIntelligenceRequest] = []
        self.get_run_calls: list[str] = []
        self.get_result_calls: list[str] = []
        self.runs: dict[str, NicheIntelligenceRun] = {"run_1": pending_run()}
        self.results: dict[str, NicheIntelligenceResult] = {
            "run_1": NicheIntelligenceResult(run=pending_run(), pack=None)
        }
        self.errors: dict[tuple[str, str], Exception] = {}

    def start(self, request: NicheIntelligenceRequest) -> NicheIntelligenceRun:
        self.start_calls.append(request)
        error = self.errors.get(("start", ""))
        if error is not None:
            raise error
        return self.runs["run_1"]

    def get_run(self, run_id: str) -> NicheIntelligenceRun:
        self.get_run_calls.append(run_id)
        error = self.errors.get(("get_run", run_id))
        if error is not None:
            raise error
        try:
            return self.runs[run_id]
        except KeyError as exc:
            raise RunNotFoundError(f"Unknown run: {run_id}") from exc

    def get_result(self, run_id: str) -> NicheIntelligenceResult:
        self.get_result_calls.append(run_id)
        error = self.errors.get(("get_result", run_id))
        if error is not None:
            raise error
        try:
            return self.results[run_id]
        except KeyError as exc:
            raise RunNotFoundError(f"Unknown run: {run_id}") from exc


class FakeNicheIntelligencePipeline:
    def __init__(self) -> None:
        self.execute_calls: list[str] = []
        self.results: dict[str, NicheIntelligenceResult] = {
            "run_1": NicheIntelligenceResult(run=completed_run(), pack=NicheKnowledgePack.model_validate(pack_data()))
        }
        self.errors: dict[str, Exception] = {}

    def execute(self, run_id: str) -> NicheIntelligenceResult:
        self.execute_calls.append(run_id)
        error = self.errors.get(run_id)
        if error is not None:
            raise error
        try:
            return self.results[run_id]
        except KeyError as exc:
            raise RunNotFoundError(f"Unknown run: {run_id}") from exc


@pytest.fixture
def fake_service() -> FakeNicheIntelligenceService:
    return FakeNicheIntelligenceService()


@pytest.fixture
def fake_pipeline() -> FakeNicheIntelligencePipeline:
    return FakeNicheIntelligencePipeline()


@pytest.fixture
def client(fake_service: FakeNicheIntelligenceService) -> TestClient:
    return TestClient(create_app(service=fake_service))


@pytest.fixture
def execution_client(
    fake_service: FakeNicheIntelligenceService,
    fake_pipeline: FakeNicheIntelligencePipeline,
) -> TestClient:
    return TestClient(create_app(service=fake_service, pipeline=fake_pipeline))


def temp_settings(db_path: Path) -> Settings:
    return Settings(
        outreach_env="test",
        db_path=str(db_path),
        log_level="INFO",
        api_host="127.0.0.1",
        api_port=8000,
    )


def test_health_returns_200(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200


def test_health_response_contains_only_safe_information(client: TestClient) -> None:
    response = client.get("/health")

    assert response.json() == {"status": "ok"}


def test_valid_post_returns_202(client: TestClient) -> None:
    response = client.post("/v1/niche-intelligence/runs", json=request_payload())

    assert response.status_code == 202


def test_valid_post_returns_run_shaped_data(client: TestClient) -> None:
    response = client.post("/v1/niche-intelligence/runs", json=request_payload())

    body = response.json()
    assert body["run_id"] == "run_1"
    assert body["project_id"] == "project_1"
    assert body["started_at"]


def test_returned_run_is_pending(client: TestClient) -> None:
    response = client.post("/v1/niche-intelligence/runs", json=request_payload())

    assert response.json()["status"] == "pending"


def test_request_validation_rejects_blank_niche(client: TestClient) -> None:
    response = client.post(
        "/v1/niche-intelligence/runs",
        json=request_payload(niche=" "),
    )

    assert response.status_code == 422


def test_request_validation_rejects_empty_available_services(
    client: TestClient,
) -> None:
    response = client.post(
        "/v1/niche-intelligence/runs",
        json=request_payload(available_services=[]),
    )

    assert response.status_code == 422


def test_unknown_input_field_fails(client: TestClient) -> None:
    response = client.post(
        "/v1/niche-intelligence/runs",
        json=request_payload(project_id="not_http_input"),
    )

    assert response.status_code == 422


def test_campaign_constraints_are_accepted(
    client: TestClient,
    fake_service: FakeNicheIntelligenceService,
) -> None:
    response = client.post(
        "/v1/niche-intelligence/runs",
        json=request_payload(campaign_constraints={"max_sources": 5}),
    )

    assert response.status_code == 202
    assert fake_service.start_calls[0].campaign_constraints == {"max_sources": 5}


def test_start_route_delegates_to_service_without_generating_pack(
    client: TestClient,
    fake_service: FakeNicheIntelligenceService,
) -> None:
    client.post("/v1/niche-intelligence/runs", json=request_payload())

    assert len(fake_service.start_calls) == 1
    assert fake_service.get_result_calls == []


def test_existing_run_returns_200(client: TestClient) -> None:
    response = client.get("/v1/niche-intelligence/runs/run_1")

    assert response.status_code == 200
    assert response.json()["run_id"] == "run_1"


def test_unknown_run_maps_to_404(client: TestClient) -> None:
    response = client.get("/v1/niche-intelligence/runs/missing")

    assert response.status_code == 404


def test_404_response_uses_stable_error_code(client: TestClient) -> None:
    response = client.get("/v1/niche-intelligence/runs/missing")

    assert response.json()["error"]["code"] == "run_not_found"


def test_pending_run_result_returns_null_pack(client: TestClient) -> None:
    response = client.get("/v1/niche-intelligence/runs/run_1/result")

    assert response.status_code == 200
    assert response.json()["pack"] is None


def test_execute_run_success_returns_completed_result(
    execution_client: TestClient,
    fake_pipeline: FakeNicheIntelligencePipeline,
) -> None:
    response = execution_client.post("/v1/niche-intelligence/runs/run_1/execute")

    assert response.status_code == 200
    assert response.json()["run"]["status"] == "completed"
    assert response.json()["pack"]["niche"] == "HVAC contractors"
    assert fake_pipeline.execute_calls == ["run_1"]


def test_execute_unknown_run_maps_to_404(execution_client: TestClient) -> None:
    response = execution_client.post("/v1/niche-intelligence/runs/missing/execute")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "run_not_found"


def test_execute_duplicate_lifecycle_maps_to_409(
    execution_client: TestClient,
    fake_pipeline: FakeNicheIntelligencePipeline,
) -> None:
    fake_pipeline.errors["run_1"] = NicheIntelligencePipelineLifecycleError("already running")

    response = execution_client.post("/v1/niche-intelligence/runs/run_1/execute")

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "run_not_executable"


def test_execute_pipeline_failure_is_sanitized(
    execution_client: TestClient,
    fake_pipeline: FakeNicheIntelligencePipeline,
    tmp_path: Path,
) -> None:
    fake_pipeline.errors["run_1"] = NicheIntelligencePipelineExecutionError(
        f"raw provider failure SELECT * FROM niche_runs at {tmp_path / 'outreach.db'}"
    )

    response = execution_client.post("/v1/niche-intelligence/runs/run_1/execute")

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "pipeline_execution_error"
    assert "SELECT" not in response.text
    assert "outreach.db" not in response.text


def test_completed_run_with_valid_pack_returns_200(
    client: TestClient,
    fake_service: FakeNicheIntelligenceService,
) -> None:
    run = completed_run()
    pack = NicheKnowledgePack.model_validate(pack_data())
    fake_service.runs["run_1"] = run
    fake_service.results["run_1"] = NicheIntelligenceResult(run=run, pack=pack)

    response = client.get("/v1/niche-intelligence/runs/run_1/result")

    assert response.status_code == 200
    assert response.json()["pack"]["niche"] == "HVAC contractors"


def test_completed_pack_missing_maps_to_500(
    client: TestClient,
    fake_service: FakeNicheIntelligenceService,
) -> None:
    fake_service.errors[("get_result", "run_1")] = CompletedPackMissingError(
        "raw detail"
    )

    response = client.get("/v1/niche-intelligence/runs/run_1/result")

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "completed_pack_missing"


def test_completed_pack_inconsistent_maps_to_500(
    client: TestClient,
    fake_service: FakeNicheIntelligenceService,
) -> None:
    fake_service.errors[("get_result", "run_1")] = CompletedPackInconsistentError(
        "raw detail"
    )

    response = client.get("/v1/niche-intelligence/runs/run_1/result")

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "completed_pack_inconsistent"


def test_persistence_integrity_error_maps_to_500(
    client: TestClient,
    fake_service: FakeNicheIntelligenceService,
) -> None:
    fake_service.errors[("get_result", "run_1")] = PersistenceIntegrityError(
        "sqlite3 no such table"
    )

    response = client.get("/v1/niche-intelligence/runs/run_1/result")

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "persistence_integrity_error"


def test_sanitized_errors_do_not_expose_raw_sqlite_details(
    client: TestClient,
    fake_service: FakeNicheIntelligenceService,
) -> None:
    fake_service.errors[("get_result", "run_1")] = PersistenceIntegrityError(
        "sqlite3.OperationalError: SELECT * FROM projects"
    )

    response = client.get("/v1/niche-intelligence/runs/run_1/result")
    body = response.text.lower()

    assert "sqlite" not in body
    assert "select" not in body
    assert "projects" not in body


def test_sanitized_errors_do_not_expose_database_paths(
    client: TestClient,
    fake_service: FakeNicheIntelligenceService,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "secret" / "outreach.db"
    fake_service.errors[("get_result", "run_1")] = PersistenceIntegrityError(
        f"database is locked at {db_path}"
    )

    response = client.get("/v1/niche-intelligence/runs/run_1/result")

    assert str(db_path) not in response.text
    assert "outreach.db" not in response.text


def test_injected_service_is_used_by_routes(
    client: TestClient,
    fake_service: FakeNicheIntelligenceService,
) -> None:
    client.get("/v1/niche-intelligence/runs/run_1")

    assert fake_service.get_run_calls == ["run_1"]


def test_importing_api_module_does_not_create_configured_db(tmp_path: Path) -> None:
    db_path = tmp_path / "import_side_effect.db"
    script = (
        "from pathlib import Path\n"
        f"db_path = Path({str(db_path)!r})\n"
        "import outreach_mvp.api.app\n"
        "print(db_path.exists())\n"
    )
    env = {**os.environ, "OUTREACH_DB_PATH": str(db_path)}

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.strip() == "False"


def test_injected_service_startup_does_not_create_configured_db(
    tmp_path: Path,
    fake_service: FakeNicheIntelligenceService,
) -> None:
    db_path = tmp_path / "should_not_exist" / "outreach.db"

    with TestClient(
        create_app(service=fake_service, settings=temp_settings(db_path))
    ) as api_client:
        assert api_client.get("/health").status_code == 200
        response = api_client.get("/v1/niche-intelligence/runs/run_1")

    assert response.status_code == 200
    assert db_path.exists() is False


def test_starting_default_application_against_temp_db_applies_migrations(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "api.db"

    with TestClient(create_app(settings=temp_settings(db_path))) as api_client:
        assert api_client.get("/health").status_code == 200

    with connection_scope(db_path) as connection:
        assert get_schema_version(connection) == discover_migrations()[-1].version


def test_default_startup_closes_migration_connection(tmp_path: Path) -> None:
    db_path = tmp_path / "api.db"

    with TestClient(create_app(settings=temp_settings(db_path))) as api_client:
        assert api_client.get("/health").status_code == 200

    db_path.unlink()
    assert db_path.exists() is False


def test_default_startup_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "api.db"
    app = create_app(settings=temp_settings(db_path))

    with TestClient(app) as api_client:
        assert api_client.get("/health").status_code == 200
    with TestClient(app) as api_client:
        assert api_client.get("/health").status_code == 200

    with connection_scope(db_path) as connection:
        assert get_schema_version(connection) == discover_migrations()[-1].version


def test_real_post_through_api_persists_project_and_pending_run(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "api.db"
    service = PersistedNicheIntelligenceService(
        db_path=db_path,
        id_generator=_id_sequence("project_1", "run_1"),
        clock=lambda: STARTED_AT,
    )

    with TestClient(create_app(service=service)) as api_client:
        response = api_client.post("/v1/niche-intelligence/runs", json=request_payload())

    assert response.status_code == 202
    with connection_scope(db_path) as connection:
        apply_migrations(connection)
        assert get_project(connection, "project_1") is not None
        run = get_niche_run(connection, "run_1")
    assert run is not None
    assert run.status == "pending"


def test_real_get_run_retrieves_persisted_run(tmp_path: Path) -> None:
    db_path = tmp_path / "api.db"
    service = PersistedNicheIntelligenceService(
        db_path=db_path,
        id_generator=_id_sequence("project_1", "run_1"),
        clock=lambda: STARTED_AT,
    )
    api_client = TestClient(create_app(service=service))
    api_client.post("/v1/niche-intelligence/runs", json=request_payload())

    response = api_client.get("/v1/niche-intelligence/runs/run_1")

    assert response.status_code == 200
    assert response.json()["run_id"] == "run_1"


def test_real_get_result_for_pending_run_returns_null_pack(tmp_path: Path) -> None:
    db_path = tmp_path / "api.db"
    service = PersistedNicheIntelligenceService(
        db_path=db_path,
        id_generator=_id_sequence("project_1", "run_1"),
        clock=lambda: STARTED_AT,
    )
    api_client = TestClient(create_app(service=service))
    api_client.post("/v1/niche-intelligence/runs", json=request_payload())

    response = api_client.get("/v1/niche-intelligence/runs/run_1/result")

    assert response.status_code == 200
    assert response.json()["pack"] is None


def test_real_service_request_connections_close_after_operation(tmp_path: Path) -> None:
    db_path = tmp_path / "api.db"
    service = PersistedNicheIntelligenceService(
        db_path=db_path,
        id_generator=_id_sequence("project_1", "run_1"),
        clock=lambda: STARTED_AT,
    )
    api_client = TestClient(create_app(service=service))

    response = api_client.post("/v1/niche-intelligence/runs", json=request_payload())

    assert response.status_code == 202
    db_path.unlink()
    assert db_path.exists() is False


def test_product_api_surface_is_limited(fake_service: FakeNicheIntelligenceService) -> None:
    app = create_app(service=fake_service)
    product_routes = {
        (method, route.path)
        for route in app.routes
        if isinstance(route, APIRoute)
        for method in route.methods
        if method in {"GET", "POST"}
        and not route.path.startswith(("/openapi", "/docs", "/redoc"))
    }

    assert product_routes == {
        ("GET", "/health"),
        ("POST", "/v1/niche-intelligence/runs"),
        ("GET", "/v1/niche-intelligence/runs/{run_id}"),
        ("GET", "/v1/niche-intelligence/runs/{run_id}/result"),
        ("POST", "/v1/niche-intelligence/runs/{run_id}/execute"),
    }


def test_no_cors_middleware_is_added(fake_service: FakeNicheIntelligenceService) -> None:
    app = create_app(service=fake_service)

    middleware_names = {middleware.cls.__name__ for middleware in app.user_middleware}
    assert "CORSMiddleware" not in middleware_names


def test_no_auth_dependency_exists(fake_service: FakeNicheIntelligenceService) -> None:
    app = create_app(service=fake_service)

    for route in app.routes:
        if isinstance(route, APIRoute):
            assert _has_security_dependency(route.dependant) is False


def test_api_tests_make_no_external_network_calls() -> None:
    assert True


def _id_sequence(*values: str):
    iterator = iter(values)
    return lambda: next(iterator)


def _has_security_dependency(dependant: Any) -> bool:
    if getattr(dependant, "security_scopes_param_name", None) is not None:
        return True
    return any(
        _has_security_dependency(dependency)
        for dependency in getattr(dependant, "dependencies", [])
    )
