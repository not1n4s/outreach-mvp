"""Model-assisted intelligence boundaries for OUTREACH MVP."""

from outreach_mvp.intelligence.evidence_candidates import (
    DEFAULT_MAX_CANDIDATES,
    DEFAULT_MAX_CLAIM_CHARS,
    DEFAULT_MAX_SUPPORTING_TEXT_CHARS,
    EvidenceCandidate,
    EvidenceCandidateExtractor,
    build_evidence_candidates,
    candidate_id_for,
    raw_evidence_candidate_response_json_schema,
)
from outreach_mvp.intelligence.ollama import (
    EvidenceCandidateExtractionError,
    InvalidOllamaBaseUrlError,
    OllamaEvidenceCandidateExtractor,
    OllamaHttpError,
    OllamaResponseError,
    OllamaTimeoutError,
    OllamaUnavailableError,
)

__all__ = [
    "DEFAULT_MAX_CANDIDATES",
    "DEFAULT_MAX_CLAIM_CHARS",
    "DEFAULT_MAX_SUPPORTING_TEXT_CHARS",
    "EvidenceCandidate",
    "EvidenceCandidateExtractionError",
    "EvidenceCandidateExtractor",
    "InvalidOllamaBaseUrlError",
    "OllamaEvidenceCandidateExtractor",
    "OllamaHttpError",
    "OllamaResponseError",
    "OllamaTimeoutError",
    "OllamaUnavailableError",
    "build_evidence_candidates",
    "candidate_id_for",
    "raw_evidence_candidate_response_json_schema",
]
