"""Explicit SQLite campaign operations; all domain JSON is validated on load."""

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from uuid import uuid4

from pydantic import ValidationError

from outreach_mvp.campaigns.contract import Campaign, CampaignRequest, Prospect, utc_now
from outreach_mvp.database.connection import connection_scope
from outreach_mvp.database.migrations import apply_migrations


class CampaignError(Exception):
    """Safe application error."""


class CampaignNotFoundError(CampaignError):
    pass


class CampaignConflictError(CampaignError):
    pass


class CampaignStore:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)

    @contextmanager
    def connection(self):
        try:
            with connection_scope(self.db_path) as connection:
                apply_migrations(connection)
                yield connection
        except (sqlite3.Error, ValidationError) as exc:
            raise CampaignError("Campaign persistence integrity failure") from exc

    def create(self, request: CampaignRequest) -> Campaign:
        now = utc_now()
        campaign = Campaign(id=str(uuid4()), request=request, created_at=now, updated_at=now)
        with self.connection() as conn:
            conn.execute("INSERT INTO campaigns(id,state,record_json) VALUES(?,?,?)",
                         (campaign.id, campaign.state, campaign.model_dump_json()))
        return campaign

    def get(self, campaign_id: str) -> Campaign:
        with self.connection() as conn:
            row = conn.execute("SELECT record_json FROM campaigns WHERE id=?", (campaign_id,)).fetchone()
            if row is None:
                raise CampaignNotFoundError("Campaign not found")
            return Campaign.model_validate_json(row[0])

    def list(self) -> list[Campaign]:
        with self.connection() as conn:
            return [Campaign.model_validate_json(row[0]) for row in
                    conn.execute("SELECT record_json FROM campaigns ORDER BY rowid DESC")]

    def save(self, campaign: Campaign) -> Campaign:
        campaign = Campaign.model_validate(campaign.model_dump(mode="json"))
        campaign.updated_at = utc_now()
        with self.connection() as conn:
            cursor = conn.execute("UPDATE campaigns SET niche_run_id=?,state=?,record_json=? WHERE id=?",
                                 (campaign.niche_run_id, campaign.state, campaign.model_dump_json(), campaign.id))
            if cursor.rowcount != 1:
                raise CampaignNotFoundError("Campaign not found")
        return campaign

    def claim(self, campaign_id: str) -> Campaign:
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT record_json FROM campaigns WHERE id=?", (campaign_id,)).fetchone()
            if row is None:
                raise CampaignNotFoundError("Campaign not found")
            campaign = Campaign.model_validate_json(row[0])
            if campaign.state != "pending":
                raise CampaignConflictError("Only pending campaigns can run")
            if conn.execute("SELECT 1 FROM campaigns WHERE state='running'").fetchone():
                raise CampaignConflictError("Another campaign is already running")
            campaign.state = "running"
            campaign.updated_at = utc_now()
            conn.execute("UPDATE campaigns SET state=?,record_json=? WHERE id=?",
                         (campaign.state, campaign.model_dump_json(), campaign.id))
            return campaign

    def save_prospect(self, prospect: Prospect) -> None:
        prospect = Prospect.model_validate(prospect.model_dump(mode="json"))
        with self.connection() as conn:
            conn.execute("INSERT INTO prospects(id,campaign_id,domain,record_json) VALUES(?,?,?,?) "
                         "ON CONFLICT(id) DO UPDATE SET record_json=excluded.record_json",
                         (prospect.id, prospect.campaign_id, prospect.domain, prospect.model_dump_json()))

    def prospects(self, campaign_id: str | None = None) -> list[Prospect]:
        with self.connection() as conn:
            rows = conn.execute("SELECT record_json FROM prospects WHERE (? IS NULL OR campaign_id=?) ORDER BY rowid",
                                (campaign_id, campaign_id))
            return [Prospect.model_validate_json(row[0]) for row in rows]

    def prospect(self, prospect_id: str) -> Prospect:
        with self.connection() as conn:
            row = conn.execute("SELECT record_json FROM prospects WHERE id=?", (prospect_id,)).fetchone()
            if row is None:
                raise CampaignNotFoundError("Prospect not found")
            return Prospect.model_validate_json(row[0])
