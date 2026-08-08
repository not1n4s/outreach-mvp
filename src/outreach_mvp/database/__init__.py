"""SQLite persistence foundation for OUTREACH MVP."""

from outreach_mvp.database.connection import connection_scope, open_connection
from outreach_mvp.database.migrations import apply_migrations, get_schema_version
from outreach_mvp.database.repositories import (
    CorruptDataError,
    NicheRunRecord,
    NicheRunStatus,
    NotFoundError,
    ProjectRecord,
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

__all__ = [
    "CorruptDataError",
    "NicheRunRecord",
    "NicheRunStatus",
    "NotFoundError",
    "ProjectRecord",
    "apply_migrations",
    "connection_scope",
    "create_niche_run",
    "create_project",
    "get_latest_niche_pack",
    "get_niche_run",
    "get_project",
    "get_schema_version",
    "list_evidence",
    "open_connection",
    "save_evidence",
    "save_niche_pack",
    "update_niche_run_status",
]
