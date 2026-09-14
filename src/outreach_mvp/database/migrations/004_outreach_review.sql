CREATE TABLE outreach_drafts (
    id TEXT PRIMARY KEY NOT NULL,
    prospect_id TEXT NOT NULL REFERENCES prospects(id),
    campaign_id TEXT NOT NULL REFERENCES campaigns(id),
    state TEXT NOT NULL,
    revision INTEGER NOT NULL,
    record_json TEXT NOT NULL,
    UNIQUE(prospect_id)
);
CREATE TABLE suppressions (
    email TEXT PRIMARY KEY NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE outreach_sends (
    draft_id TEXT NOT NULL REFERENCES outreach_drafts(id),
    part INTEGER NOT NULL CHECK(part BETWEEN 0 AND 2),
    state TEXT NOT NULL CHECK(state IN ('sending','sent','unknown')),
    created_at TEXT NOT NULL,
    PRIMARY KEY(draft_id,part)
);
