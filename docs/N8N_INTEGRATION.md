# n8n Integration

The OUTREACH MVP HTTP API is a local/private adapter for n8n or another local orchestrator. It is not authenticated yet and must not be exposed publicly without later security work.

## Start The API

Install the project locally, then run:

```bash
python scripts/run_api.py
```

The script reads:

```text
OUTREACH_API_HOST
OUTREACH_API_PORT
OUTREACH_DB_PATH
```

Defaults are `127.0.0.1`, port `8000`, and `data/outreach.db`. Loopback binding is safer for host-only access. Docker Desktop container-to-host access may require binding appropriately for your local networking setup.

You can also run Uvicorn directly:

```bash
python -m uvicorn outreach_mvp.api.app:app --host 127.0.0.1 --port 8000
```

## Start A Niche Intelligence Run

Use an n8n HTTP Request node:

```http
POST /v1/niche-intelligence/runs
Content-Type: application/json
```

Example payload:

```json
{
  "niche": "HVAC contractors",
  "geography": "Ohio",
  "available_services": [
    "Website development",
    "Lead capture automation"
  ]
}
```

Expected response is a pending `NicheIntelligenceRun`. Actual intelligence generation is not implemented yet, so starting a run currently creates persisted run metadata only.

If n8n runs in Docker Desktop and the Python API runs directly on the host machine, the conceptual URL is commonly:

```text
http://host.docker.internal:8000/v1/niche-intelligence/runs
```

This convention does not work in every Docker/Linux configuration. Actual connectivity will be smoke-tested separately.

## Responsibilities

n8n should send requests, receive run metadata, later poll run/result endpoints, and orchestrate retries.

The Python application owns validation, persistence, and business/application logic.
