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

Expected response is a pending `NicheIntelligenceRun`.

If n8n runs in Docker Desktop and the Python API runs directly on the host machine, the conceptual URL is commonly:

```text
http://host.docker.internal:8000/v1/niche-intelligence/runs
```

This convention does not work in every Docker/Linux configuration. Actual connectivity will be smoke-tested separately.

## Execute A Run

After creating a run, invoke the synchronous Phase 1 execution endpoint:

```http
POST /v1/niche-intelligence/runs/{run_id}/execute
```

The conceptual Docker Desktop host URL is:

```text
http://host.docker.internal:8000/v1/niche-intelligence/runs/{run_id}/execute
```

Task 17 execution is synchronous. n8n should use an appropriate HTTP timeout, treat `409` as an already-terminal or already-running lifecycle conflict, and create a new run for a fresh retry after a failed run. On success, the response contains `NicheIntelligenceResult` with the completed run and persisted `NicheKnowledgePack`. n8n may also call the existing run/result GET endpoints later to inspect state.

## Responsibilities

n8n should send requests, receive run metadata, invoke execution, later poll run/result endpoints, and orchestrate retries at the workflow level.

The Python application owns validation, persistence, and business/application logic.

## Campaign Queue

Import `workflows/n8n/outreach_campaign_queue.json` into the existing local n8n instance, review its host/port, then activate/publish it. This two-node workflow calls `POST /v1/automation/tick` once per minute, with retries disabled and a long synchronous HTTP timeout. n8n's Schedule Trigger requires an active/published workflow (see [official documentation](https://docs.n8n.io/integrations/builtin/core-nodes/n8n-nodes-base.scheduletrigger)). The included file is deliberately inactive until installed in the operator's instance.

Create campaigns in the console (or `POST /v1/campaigns`), then set Auto Run and a due time in Automation. The backend creates the persisted niche run and performs research, discovery, qualification, audit and drafting. Each tick starts at most one due pending campaign. Only one campaign can claim execution at a time. Terminal campaigns are never automatically rerun, and campaign execution never sends email. Inspect `/v1/campaigns/{id}`, `/v1/outreach`, or the console afterward. `/v1/automation` reports the last tick received by the current API process; absence means scheduling has not been verified.

The browser can be closed. Keep Python, the provider services and n8n running. `host.docker.internal` is the usual Docker Desktop host address; loopback-only binding may not be reachable from the container on every setup. Verify connectivity from your actual n8n container. Only explicitly set `OUTREACH_API_HOST=0.0.0.0` if needed on a trusted private network with suitable firewall restrictions; the startup helper never broadens binding automatically.

The workflow handoff is provided, not installed/activated during fixture-based acceptance. No live scheduled campaign or real outreach was executed.
