# Architecture

OUTREACH MVP is local-first and single-user.

Approved boundaries for the current foundation:

- Python owns durable business logic.
- n8n is orchestration only.
- SQLite is the initial persistence layer.
- Phase 1 Niche Intelligence Engine is the first real product milestone.
- Later modules remain separable.
- No new paid runtime dependency before first sale without explicit approval.
- Ollama is deferred.
- FACT / INFERENCE / SOURCE EVIDENCE / CONFIDENCE must be preserved.
- No UI is currently required.

The selected Python package layout is `src/outreach_mvp`. The PRD mentioned `app/` as a possible structure, but this foundation uses the standard `src/` layout to keep imports, packaging, and tests explicit.

Later modules are intentionally not designed in detail here. They should be added only when their phase is approved.
