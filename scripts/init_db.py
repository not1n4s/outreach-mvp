"""Initialize the configured local SQLite database.

Usage:
    python scripts/init_db.py
"""

from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from outreach_mvp.config import load_config  # noqa: E402
from outreach_mvp.database import apply_migrations, connection_scope, get_schema_version  # noqa: E402


def main() -> None:
    settings = load_config()
    with connection_scope(settings.db_path) as connection:
        apply_migrations(connection)
        print(f"Initialized {settings.db_path} at schema version {get_schema_version(connection)}")


if __name__ == "__main__":
    main()
