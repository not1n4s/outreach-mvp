"""Evidence domain contract for facts and inferences."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import AnyHttpUrl, AwareDatetime, BaseModel, ConfigDict, Field
from pydantic import StringConstraints, TypeAdapter


NonEmptyStr = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, pattern=r"\S"),
]
EvidenceTextStr = Annotated[
    str,
    StringConstraints(min_length=1, pattern=r"\S"),
]


class EvidenceClassification(StrEnum):
    FACT = "FACT"
    INFERENCE = "INFERENCE"


class SourceEvidence(BaseModel):
    """Directly observed source evidence supporting a FACT."""

    model_config = ConfigDict(extra="forbid")

    url: AnyHttpUrl
    source_type: NonEmptyStr
    retrieved_at: AwareDatetime
    evidence_text: EvidenceTextStr


class _EvidenceBase(BaseModel):
    """Shared fields for evidence records."""

    model_config = ConfigDict(extra="forbid")

    id: NonEmptyStr
    claim: NonEmptyStr
    confidence: float = Field(ge=0.0, le=1.0)


class FactEvidenceRecord(_EvidenceBase):
    """A directly observed fact supported by source evidence."""

    classification: Literal[EvidenceClassification.FACT]
    source: SourceEvidence
    based_on: list[NonEmptyStr] = Field(default_factory=list, max_length=0)
    rationale: NonEmptyStr | None = None


class InferenceEvidenceRecord(_EvidenceBase):
    """A reasoned inference based on one or more evidence records."""

    classification: Literal[EvidenceClassification.INFERENCE]
    source: None = None
    based_on: list[NonEmptyStr] = Field(min_length=1)
    rationale: NonEmptyStr


EvidenceRecord = Annotated[
    FactEvidenceRecord | InferenceEvidenceRecord,
    Field(discriminator="classification"),
]

EvidenceRecordAdapter = TypeAdapter(EvidenceRecord)


def validate_evidence_record(value: object) -> FactEvidenceRecord | InferenceEvidenceRecord:
    """Validate an evidence record through the canonical discriminated union."""

    return EvidenceRecordAdapter.validate_python(value)


def evidence_record_json_schema() -> dict:
    """Return the JSON Schema for the canonical evidence record contract."""

    schema = EvidenceRecordAdapter.json_schema()
    schema["title"] = "EvidenceRecord"
    return schema
