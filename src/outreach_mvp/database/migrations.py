"""Forward-only SQLite migrations using PRAGMA user_version."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import re
import sqlite3


LOGGER = logging.getLogger(__name__)
MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
MIGRATION_FILENAME_RE = re.compile(r"^(?P<version>\d{3})_[a-z0-9_]+\.sql$")


@dataclass(frozen=True)
class Migration:
    version: int
    path: Path
    sql: str


def get_schema_version(connection: sqlite3.Connection) -> int:
    row = connection.execute("PRAGMA user_version").fetchone()
    return int(row[0])


def discover_migrations(migrations_dir: Path = MIGRATIONS_DIR) -> list[Migration]:
    migrations: list[Migration] = []
    versions: dict[int, Path] = {}

    for path in sorted(migrations_dir.glob("*.sql")):
        match = MIGRATION_FILENAME_RE.match(path.name)
        if match is None:
            raise ValueError(f"Malformed migration filename: {path.name}")

        version = int(match.group("version"))
        if version in versions:
            raise ValueError(
                "Duplicate migration version "
                f"{version:03d}: {versions[version].name}, {path.name}"
            )
        versions[version] = path
        migrations.append(
            Migration(
                version=version,
                path=path,
                sql=path.read_text(encoding="utf-8"),
            )
        )

    migrations = sorted(migrations, key=lambda migration: migration.version)
    _validate_contiguous_versions(migrations)
    return migrations


def apply_migrations(
    connection: sqlite3.Connection,
    migrations_dir: Path = MIGRATIONS_DIR,
) -> int:
    """Apply unapplied numbered migrations and return the final schema version."""

    current_version = get_schema_version(connection)
    for migration in discover_migrations(migrations_dir):
        if migration.version <= current_version:
            continue
        expected_version = current_version + 1
        if migration.version != expected_version:
            raise ValueError(
                "Missing migration version "
                f"{expected_version:03d} before {migration.path.name}"
            )

        LOGGER.info("Applying SQLite migration %s", migration.path.name)
        script = (
            "BEGIN;\n"
            f"{migration.sql.rstrip()}\n"
            f"PRAGMA user_version = {migration.version};\n"
            "COMMIT;"
        )
        try:
            connection.executescript(script)
        except sqlite3.Error:
            connection.rollback()
            raise
        current_version = migration.version

    return get_schema_version(connection)


def _validate_contiguous_versions(migrations: list[Migration]) -> None:
    if not migrations:
        return
    expected_versions = list(range(1, migrations[-1].version + 1))
    actual_versions = [migration.version for migration in migrations]
    if actual_versions != expected_versions:
        missing_versions = sorted(set(expected_versions) - set(actual_versions))
        if migrations[0].version != 1:
            raise ValueError("Migration versions must begin at 001")
        raise ValueError(
            "Missing migration version(s): "
            + ", ".join(f"{version:03d}" for version in missing_versions)
        )
