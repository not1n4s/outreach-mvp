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

SQLite persistence is implemented with Python's standard-library `sqlite3`. Migrations are numbered forward-only SQL files, and `PRAGMA user_version` tracks the applied schema version. The current Phase 1 persistence tables are `projects`, `niche_runs`, `evidence_records`, and `niche_packs`; final Niche Knowledge Pack snapshots are persisted as validated JSON.

`NicheIntelligenceRequest` is the application input contract. `NicheIntelligenceRun` represents execution state, and `NicheIntelligenceResult` represents a run plus an optional final Niche Knowledge Pack. `NicheIntelligenceService` is transport-independent: it does not expose HTTP, n8n, provider, or SQLite connection details. `PersistedNicheIntelligenceService` currently only creates and tracks pending runs and retrieves persisted results; actual intelligence generation is intentionally not implemented yet.

HTTP is a thin local/private adapter over `NicheIntelligenceService`. n8n calls the HTTP boundary, but routes do not own domain or persistence logic. The API is currently internal-only and has no authentication or browser/CORS configuration.

Phase 1 research acquisition begins with provider-neutral contracts: `SearchProvider` accepts a `SearchRequest` and returns `SearchResult` metadata; `PageFetcher` retrieves a selected URL and returns a `RetrievedPage`. `SearXNGSearchProvider` is the initial zero-cost concrete search adapter behind `SearchProvider`; it calls the configured SearXNG JSON API and remains replaceable. SearXNG runtime installation and Docker setup are intentionally separate, and no search occurs automatically yet. `HttpPageFetcher` handles ordinary bounded HTTP retrieval only; browser/Playwright retrieval remains deferred. `RetrievedPage` is raw retrieval material, not evidence, and evidence extraction happens in a later layer.

The deterministic research content path is `SearchProvider` -> `SearchResult` -> `PageFetcher` -> `RetrievedPage` -> `ContentExtractor` -> `ExtractedDocument` -> `PassageSegmenter` -> `ResearchPassage`. `ExtractedDocument` is cleaned transient research material, not evidence: it contains extracted text and source metadata but no claims, FACT/INFERENCE classification, confidence, or scores. `BasicContentExtractor` uses standard-library parsing only, performs no network calls, and involves no LLM. `ResearchPassage` objects are deterministic contiguous source spans with deterministic hash-based IDs and copied provenance; they are not `EvidenceRecord` objects, and semantic relevance/evidence extraction comes later. Advanced boilerplate/article extraction and Playwright/browser fallback remain deferred.

The first model-assisted reasoning boundary is `ResearchPassage` -> `EvidenceCandidateExtractor` -> `EvidenceCandidate`. `OllamaEvidenceCandidateExtractor` is the initial local implementation using Ollama with `qwen3.5:4b`, but the interface remains provider-neutral. Model output is untrusted: Python validates exact `supporting_text` substring grounding against the input passage and generates deterministic candidate IDs. Passage text is treated as untrusted source data and delimited in prompts; this reduces prompt-injection risk but does not prove semantic correctness.

Semantic verification is a second, separate boundary: `ResearchPassage` -> `EvidenceCandidateExtractor` -> `EvidenceCandidate` -> `EvidenceCandidateVerifier` -> `CandidateVerificationResult`. Task 11 grounding is syntactic/source-span grounding; Task 12A classifies whether each candidate claim is directly supported by its own quote. `SUPPORTED_FACT` is not yet a canonical `EvidenceRecord`, and `INFERENCE_OR_OVERREACH` is not yet an `InferenceEvidenceRecord`. Canonical promotion, source metadata assembly, and evidence graph handling remain separate future work. `OllamaEvidenceCandidateVerifier` is the initial local verifier, but verification remains provider-neutral behind `EvidenceCandidateVerifier`.

Deterministic FACT promotion combines `RetrievedPage`, `ResearchPassage`, `EvidenceCandidate`, and `CandidateVerificationResult` into a canonical `FactEvidenceRecord` only when the verifier returned `SUPPORTED_FACT`. Promotion contains no LLM reasoning: it validates the passage/candidate/verification IDs, requires the exact supporting span, validates the passage URL against the final fetched URL, uses `RetrievedPage.retrieved_at` as source provenance, stores the exact supporting span as `SourceEvidence.evidence_text`, and carries verification confidence as support confidence. The resulting FACT still represents what the source states, not independent real-world corroboration. `INFERENCE_OR_OVERREACH` is not promoted in this stage.

Baseline research planning is deterministic: `NicheIntelligenceRequest` -> `BaselineResearchPlanner` -> `NicheResearchPlan` -> `ResearchQuestion[]` -> `SearchQuery[]`. Plans contain questions and bounded search queries, not answers, facts, evidence, or confidence. Each current Niche Knowledge Pack research area receives baseline coverage: business model, economics, customer acquisition, pain points, buying/negative/timing signals, prospect profiles, rejection criteria through the required `prospect_profiles.reject` structure, service opportunities, and scoring inputs. The baseline emits 11 investigation questions with no more than 22 search queries. Campaign constraints are accepted by the request contract but are not interpreted by the baseline planner, because they belong to later campaign behavior rather than reusable niche research taxonomy. Search execution, evidence collection, model activity, and Knowledge Pack synthesis remain separate later steps; model-assisted research expansion should be added only if evidence gaps justify it.

Single-query research execution is the first bounded orchestration slice: `SearchQuery` -> `ResearchQueryExecutor` -> `SearchProvider` -> `PageFetcher` -> `ContentExtractor` -> `PassageSegmenter` -> `EvidenceCandidateExtractor` -> `EvidenceCandidateVerifier` -> FACT promotion -> `ResearchQueryExecutionResult`. `SequentialResearchQueryExecutor` executes exactly one `SearchQuery` with injected provider interfaces, never a full `NicheResearchPlan`. Explicit max search-result, page, and global passage budgets protect local CPU/model runtime; the current deterministic order is provider rank -> unique final page URL -> segmenter ordinal. Recoverable external/content failures become sanitized issues, while internal promotion/invariant failures are fatal. Canonical facts deduplicate by deterministic evidence ID, and the executor adds no orchestration-level retries because underlying providers own their retry policies. Task 14B later decides how to run a whole plan.

Later modules are intentionally not designed in detail here. They should be added only when their phase is approved.
