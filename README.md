# OUTREACH MVP

OUTREACH MVP is a local-first sales intelligence and outreach system for one operator. Its purpose is to turn a niche, geography, and available services into prioritized, evidence-backed prospects with explainable recommendations.

Current phase: Phase 0 Foundation.

First product milestone: Phase 1 Niche Intelligence Engine.

Discovery, qualification, audit, outreach, learning, UI, n8n workflows, and LLM runtime integrations are not implemented yet.

## Local Development

Requires Python 3.11+.

```bash
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -e ".[dev]"
```

## Tests

```bash
python -m pytest
```

## Database

Initialize or migrate the configured local SQLite database with:

```bash
python scripts/init_db.py
```

## Local HTTP API

Start the local/private API for n8n invocation with:

```bash
python scripts/run_api.py
```

The default endpoint is `http://127.0.0.1:8000`. The API is not authenticated yet and should not be exposed publicly.

## Schemas

This repository contains generated JSON Schemas for the evidence contract and Niche Knowledge Pack contract. Regenerate them from the canonical Pydantic models with:

```bash
python scripts/export_schemas.py
```
