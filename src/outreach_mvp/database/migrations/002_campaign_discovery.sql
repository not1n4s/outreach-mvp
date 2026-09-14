CREATE TABLE campaigns (
    id TEXT PRIMARY KEY NOT NULL,
    niche_run_id TEXT REFERENCES niche_runs(id),
    state TEXT NOT NULL CHECK(state IN ('pending','running','paused','review','failed')),
    record_json TEXT NOT NULL
);
CREATE TABLE prospects (
    id TEXT PRIMARY KEY NOT NULL,
    campaign_id TEXT NOT NULL REFERENCES campaigns(id),
    domain TEXT NOT NULL,
    record_json TEXT NOT NULL,
    UNIQUE(campaign_id, domain)
);
CREATE INDEX prospects_campaign ON prospects(campaign_id);
