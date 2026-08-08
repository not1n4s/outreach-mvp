"""Domain models for OUTREACH MVP."""

from outreach_mvp.models.evidence import (
    EvidenceClassification,
    EvidenceRecord,
    EvidenceRecordAdapter,
    FactEvidenceRecord,
    InferenceEvidenceRecord,
    SourceEvidence,
    evidence_record_json_schema,
    validate_evidence_record,
)

__all__ = [
    "EvidenceClassification",
    "EvidenceRecord",
    "EvidenceRecordAdapter",
    "FactEvidenceRecord",
    "InferenceEvidenceRecord",
    "SourceEvidence",
    "evidence_record_json_schema",
    "validate_evidence_record",
]
