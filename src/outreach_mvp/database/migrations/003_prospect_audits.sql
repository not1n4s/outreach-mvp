CREATE TABLE prospect_audits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prospect_id TEXT NOT NULL REFERENCES prospects(id),
    record_json TEXT NOT NULL
);
CREATE INDEX prospect_audits_prospect ON prospect_audits(prospect_id);
