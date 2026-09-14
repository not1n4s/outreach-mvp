# OUTREACH MVP

OUTREACH MVP is a local-first sales intelligence and outreach system for one operator. Its purpose is to turn a niche, geography, and available services into prioritized, evidence-backed prospects with explainable recommendations.

Implemented: niche intelligence, bounded business discovery, explainable qualification, prospect-specific audits, evidence-linked outreach drafts, human review, outcomes and a local operator console. The automated tests use deterministic provider fixtures; they are not proof of real-world campaign yield or sales performance.

## Start The Console

```powershell
.\start_outreach.ps1
# Check services without starting anything:
.\start_outreach.ps1 -CheckOnly
# Also start existing Docker n8n/SearXNG containers and local Ollama where installed:
.\start_outreach.ps1 -StartDependencies
```

Open `http://localhost:8000/operator`. `START_OUTREACH.bat` is also available. The helper reads literal `OUTREACH_*` values from `.env` without overriding existing process environment variables. It never installs containers, downloads models, kills processes or requires elevation. API logs go to ignored `logs/` files.

Required for live campaign execution: the local API/SQLite, a working SearXNG JSON API, Ollama and the configured model (`qwen3.5:4b` by default). n8n is needed only for scheduled execution. Docker being offline does not prevent opening the console or reviewing existing data.

Create a campaign, select services and optional city/search areas, then run it. The synchronous server owns the pipeline; the browser may close. Campaigns stop at review, and weak evidence or missing published email produces no draft. Discovery counts are targets, not guarantees; unverified identities and geography remain on hold. Pause is cooperative between bounded operations; a paused/failed campaign is not silently restarted. Create a new campaign for a fresh attempt.

Real sending is **off by default**. Approval never sends email. Approved messages can be exported as EML, or explicitly sent through an existing configured SMTP mailbox after setting the sender fields and `OUTREACH_ALLOW_SEND=1`. Sending requires a separate confirmation for every initial/follow-up message. No paid mail provider is required or installed. Unknown delivery attempts are never retried automatically. Record externally observed replies/outcomes in Results; automatic mailbox ingestion is not implemented.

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

See `docs/N8N_INTEGRATION.md` for the included scheduler workflow and Docker host access. The API is private/local-only. Browser cross-origin mutations are rejected; that is not authentication. Add appropriate security before exposing it to any untrusted network.

## Schemas

This repository contains generated JSON Schemas for the evidence contract and Niche Knowledge Pack contract. Regenerate them from the canonical Pydantic models with:

```bash
python scripts/export_schemas.py
```
