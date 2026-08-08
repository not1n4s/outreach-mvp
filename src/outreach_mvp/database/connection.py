"""SQLite connection helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import sqlite3

from outreach_mvp.config import load_config


def open_connection(
    db_path: str | Path | None = None,
    *,
    timeout: float = 5.0,
) -> sqlite3.Connection:
    """Open a SQLite connection with project defaults applied."""

    resolved_path = Path(load_config().db_path if db_path is None else db_path)
    if str(resolved_path) != ":memory:":
        resolved_path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(str(resolved_path), timeout=timeout)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 5000")
    return connection


@contextmanager
def connection_scope(
    db_path: str | Path | None = None,
    *,
    timeout: float = 5.0,
) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection and always close it when the scope exits."""

    connection = open_connection(db_path, timeout=timeout)
    try:
        with connection:
            yield connection
    finally:
        connection.close()
