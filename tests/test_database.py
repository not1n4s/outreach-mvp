from __future__ import annotations

import sqlite3

import pytest

from outreach_mvp.database.connection import connection_scope
from outreach_mvp.database.migrations import apply_migrations, get_schema_version, discover_migrations, MIGRATIONS_DIR


def test_empty_temp_path_creates_database_successfully(tmp_path) -> None:
    db_path = tmp_path / "nested" / "outreach.db"

    with connection_scope(db_path) as connection:
        apply_migrations(connection)

    assert db_path.exists()


def test_initial_migration_produces_expected_four_tables(tmp_path) -> None:
    import shutil
    initial = tmp_path / "initial"
    initial.mkdir()
    shutil.copy2(MIGRATIONS_DIR / "001_phase1_foundation.sql", initial)
    with connection_scope(tmp_path / "outreach.db") as connection:
        apply_migrations(connection, initial)
        tables = {
            row["name"]
            for row in connection.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                    AND name NOT LIKE 'sqlite_%'
                """
            )
        }

    assert tables == {
        "projects",
        "niche_runs",
        "evidence_records",
        "niche_packs",
    }


def test_user_version_becomes_latest(tmp_path) -> None:
    with connection_scope(tmp_path / "outreach.db") as connection:
        apply_migrations(connection)

        assert get_schema_version(connection) == discover_migrations()[-1].version


def test_running_migrations_twice_is_idempotent(tmp_path) -> None:
    with connection_scope(tmp_path / "outreach.db") as connection:
        first_version = apply_migrations(connection)
        second_version = apply_migrations(connection)
        project_count = connection.execute(
            "SELECT count(*) FROM sqlite_master WHERE name = 'projects'"
        ).fetchone()[0]

    assert first_version == discover_migrations()[-1].version
    assert second_version == first_version
    assert project_count == 1


def test_foreign_keys_pragma_is_enabled(tmp_path) -> None:
    with connection_scope(tmp_path / "outreach.db") as connection:
        enabled = connection.execute("PRAGMA foreign_keys").fetchone()[0]

    assert enabled == 1


def test_malformed_migration_filename_fails(tmp_path) -> None:
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()
    (migrations_dir / "bad_name.sql").write_text("SELECT 1;", encoding="utf-8")

    with connection_scope(tmp_path / "outreach.db") as connection:
        with pytest.raises(ValueError, match="Malformed migration filename"):
            apply_migrations(connection, migrations_dir)


def test_duplicate_migration_version_fails(tmp_path) -> None:
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()
    (migrations_dir / "001_first.sql").write_text("SELECT 1;", encoding="utf-8")
    (migrations_dir / "001_second.sql").write_text("SELECT 2;", encoding="utf-8")

    with connection_scope(tmp_path / "outreach.db") as connection:
        with pytest.raises(ValueError, match="Duplicate migration version"):
            apply_migrations(connection, migrations_dir)


def test_migrations_001_and_002_are_accepted(tmp_path) -> None:
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()
    (migrations_dir / "001_first.sql").write_text(
        "CREATE TABLE first_table (id TEXT PRIMARY KEY);",
        encoding="utf-8",
    )
    (migrations_dir / "002_second.sql").write_text(
        "CREATE TABLE second_table (id TEXT PRIMARY KEY);",
        encoding="utf-8",
    )

    with connection_scope(tmp_path / "outreach.db") as connection:
        version = apply_migrations(connection, migrations_dir)

        assert version == 2


def test_migrations_001_and_003_without_002_fail(tmp_path) -> None:
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()
    (migrations_dir / "001_first.sql").write_text("SELECT 1;", encoding="utf-8")
    (migrations_dir / "003_third.sql").write_text("SELECT 3;", encoding="utf-8")

    with connection_scope(tmp_path / "outreach.db") as connection:
        with pytest.raises(ValueError, match="Missing migration version"):
            apply_migrations(connection, migrations_dir)


def test_existing_database_at_version_one_with_only_003_pending_fails(tmp_path) -> None:
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()
    (migrations_dir / "001_first.sql").write_text("SELECT 1;", encoding="utf-8")
    (migrations_dir / "003_third.sql").write_text("SELECT 3;", encoding="utf-8")

    with connection_scope(tmp_path / "outreach.db") as connection:
        connection.execute("PRAGMA user_version = 1")

        with pytest.raises(ValueError, match="Missing migration version"):
            apply_migrations(connection, migrations_dir)


def test_migration_updates_user_version_only_after_success(tmp_path) -> None:
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()
    (migrations_dir / "001_failing.sql").write_text(
        """
        CREATE TABLE should_rollback (id TEXT PRIMARY KEY);
        THIS IS INVALID SQL;
        """,
        encoding="utf-8",
    )

    with connection_scope(tmp_path / "outreach.db") as connection:
        with pytest.raises(sqlite3.Error):
            apply_migrations(connection, migrations_dir)

        assert get_schema_version(connection) == 0
        table = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table' AND name = 'should_rollback'
            """
        ).fetchone()
        assert table is None


@pytest.mark.parametrize("upgrade", [False, True])
def test_all_product_migrations_preserve_existing_data(tmp_path, upgrade):
    import shutil
    initial = tmp_path / "initial"
    initial.mkdir()
    shutil.copy2(MIGRATIONS_DIR / "001_phase1_foundation.sql", initial)
    with connection_scope(tmp_path / "upgrade.db") as connection:
        if upgrade:
            apply_migrations(connection, initial)
            connection.execute(
                "INSERT INTO projects VALUES(?,?,?,?,?,?,?)",
                ("existing", "Synthetic niche", "Test geography", '["Service"]', None,
                 "2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00"),
            )
            connection.commit()
        assert apply_migrations(connection) == 5
        assert apply_migrations(connection) == 5
        tables = {r[0] for r in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
        assert tables == {"projects", "niche_runs", "evidence_records", "niche_packs",
                          "campaigns", "prospects", "prospect_audits", "outreach_drafts",
                          "suppressions", "outreach_sends", "outreach_outcomes"}
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert connection.execute("SELECT count(*) FROM projects").fetchone()[0] == int(upgrade)
        if upgrade:
            assert connection.execute("SELECT niche FROM projects WHERE id='existing'").fetchone()[0] == "Synthetic niche"
