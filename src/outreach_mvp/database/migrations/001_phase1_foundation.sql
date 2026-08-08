CREATE TABLE projects (
    id TEXT PRIMARY KEY,
    niche TEXT NOT NULL,
    geography TEXT NOT NULL,
    available_services_json TEXT NOT NULL,
    campaign_constraints_json TEXT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    CHECK (length(trim(id)) > 0),
    CHECK (length(trim(niche)) > 0),
    CHECK (length(trim(geography)) > 0),
    CHECK (length(trim(available_services_json)) > 0),
    CHECK (length(trim(created_at)) > 0),
    CHECK (length(trim(updated_at)) > 0)
);

CREATE TABLE niche_runs (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    completed_at TEXT NULL,
    schema_version TEXT NOT NULL,
    error_message TEXT NULL,
    CHECK (length(trim(id)) > 0),
    CHECK (length(trim(project_id)) > 0),
    CHECK (status IN ('pending', 'running', 'completed', 'failed')),
    CHECK (length(trim(started_at)) > 0),
    CHECK (length(trim(schema_version)) > 0),
    CHECK (status != 'completed' OR completed_at IS NOT NULL),
    FOREIGN KEY (project_id) REFERENCES projects(id)
);

CREATE TABLE evidence_records (
    id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    classification TEXT NOT NULL,
    record_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (run_id, id),
    CHECK (length(trim(id)) > 0),
    CHECK (length(trim(run_id)) > 0),
    CHECK (classification IN ('FACT', 'INFERENCE')),
    CHECK (length(trim(record_json)) > 0),
    CHECK (length(trim(created_at)) > 0),
    FOREIGN KEY (run_id) REFERENCES niche_runs(id)
);

CREATE TABLE niche_packs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    pack_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    CHECK (length(trim(run_id)) > 0),
    CHECK (length(trim(schema_version)) > 0),
    CHECK (length(trim(pack_json)) > 0),
    CHECK (length(trim(created_at)) > 0),
    FOREIGN KEY (run_id) REFERENCES niche_runs(id)
);

CREATE INDEX idx_niche_runs_project_id ON niche_runs(project_id);
CREATE INDEX idx_evidence_records_run_id ON evidence_records(run_id);
CREATE INDEX idx_niche_packs_run_id ON niche_packs(run_id);
