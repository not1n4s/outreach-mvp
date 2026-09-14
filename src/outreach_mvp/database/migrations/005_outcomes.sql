CREATE TABLE outreach_outcomes (
    id TEXT PRIMARY KEY NOT NULL,
    draft_id TEXT NOT NULL REFERENCES outreach_drafts(id),
    kind TEXT NOT NULL,
    record_json TEXT NOT NULL
);
CREATE INDEX outreach_outcomes_draft ON outreach_outcomes(draft_id);
