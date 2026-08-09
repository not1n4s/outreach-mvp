from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from pydantic import ValidationError
import pytest

from outreach_mvp.models.evidence import (
    EvidenceClassification,
    SourceEvidence,
    validate_evidence_record,
)


RETRIEVED_AT = datetime(2026, 8, 8, 12, 0, tzinfo=timezone.utc)


def source_data() -> dict:
    return {
        "url": "https://example.com/research/page",
        "source_type": "public_web_page",
        "retrieved_at": RETRIEVED_AT,
        "evidence_text": "The website states emergency service is available.",
    }


def fact_data(**overrides: object) -> dict:
    data = {
        "id": "ev_fact_001",
        "classification": EvidenceClassification.FACT,
        "claim": "The business offers emergency service.",
        "source": source_data(),
        "based_on": [],
        "rationale": None,
        "confidence": 0.95,
    }
    data.update(overrides)
    return data


def inference_data(**overrides: object) -> dict:
    data = {
        "id": "ev_inference_001",
        "classification": EvidenceClassification.INFERENCE,
        "claim": "After-hours lead capture may matter for this business.",
        "source": None,
        "based_on": ["ev_fact_001"],
        "rationale": "Emergency service suggests customers may need help outside normal hours.",
        "confidence": 0.72,
    }
    data.update(overrides)
    return data


def test_valid_fact_passes() -> None:
    record = validate_evidence_record(fact_data())

    assert record.classification == EvidenceClassification.FACT
    assert record.source is not None


def test_fact_without_source_fails() -> None:
    with pytest.raises(ValidationError):
        validate_evidence_record(fact_data(source=None))


def test_fact_with_based_on_references_fails() -> None:
    with pytest.raises(ValidationError):
        validate_evidence_record(fact_data(based_on=["ev_other"]))


def test_valid_inference_passes() -> None:
    record = validate_evidence_record(inference_data())

    assert record.classification == EvidenceClassification.INFERENCE
    assert record.based_on == ["ev_fact_001"]


def test_inference_with_direct_source_fails() -> None:
    with pytest.raises(ValidationError):
        validate_evidence_record(inference_data(source=source_data()))


def test_inference_with_no_based_on_references_fails() -> None:
    with pytest.raises(ValidationError):
        validate_evidence_record(inference_data(based_on=[]))


@pytest.mark.parametrize("rationale", [None, "", "   "])
def test_inference_with_missing_or_blank_rationale_fails(
    rationale: str | None,
) -> None:
    with pytest.raises(ValidationError):
        validate_evidence_record(inference_data(rationale=rationale))


def test_confidence_below_zero_fails() -> None:
    with pytest.raises(ValidationError):
        validate_evidence_record(fact_data(confidence=-0.01))


def test_confidence_above_one_fails() -> None:
    with pytest.raises(ValidationError):
        validate_evidence_record(fact_data(confidence=1.01))


@pytest.mark.parametrize("claim", ["", "   "])
def test_empty_or_whitespace_claim_fails(claim: str) -> None:
    with pytest.raises(ValidationError):
        validate_evidence_record(fact_data(claim=claim))


@pytest.mark.parametrize("evidence_text", ["", "   ", "\n\t  \n"])
def test_empty_or_whitespace_evidence_text_fails(evidence_text: str) -> None:
    source = source_data()
    source["evidence_text"] = evidence_text

    with pytest.raises(ValidationError):
        SourceEvidence.model_validate(source)


@pytest.mark.parametrize(
    "evidence_text",
    [
        "  source text",
        "source text  ",
        "source\n\ntext",
        "source\t\ttext",
        "source   text",
        "source text!",
        "café source text",
    ],
)
def test_evidence_text_preserves_exact_nonblank_text(evidence_text: str) -> None:
    source = source_data()
    source["evidence_text"] = evidence_text

    validated = SourceEvidence.model_validate(source)

    assert validated.evidence_text == evidence_text


def test_naive_retrieved_at_datetime_fails() -> None:
    source = source_data()
    source["retrieved_at"] = datetime(2026, 8, 8, 12, 0)

    with pytest.raises(
        ValidationError,
    ):
        SourceEvidence.model_validate(source)


def test_timezone_aware_retrieved_at_passes() -> None:
    source = SourceEvidence.model_validate(source_data())

    assert source.retrieved_at.tzinfo is not None


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        validate_evidence_record(fact_data(unexpected="not allowed"))


def test_json_schema_exporter_creates_expected_schema_file(tmp_path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "scripts/export_schemas.py",
            "--output-dir",
            str(tmp_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    schema_path = tmp_path / "evidence.schema.json"
    assert schema_path.exists()
    assert str(schema_path) in result.stdout

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert schema["title"] == "EvidenceRecord"


def test_committed_evidence_schema_matches_generated_schema(tmp_path) -> None:
    subprocess.run(
        [
            sys.executable,
            "scripts/export_schemas.py",
            "--output-dir",
            str(tmp_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    committed_schema = json.loads(
        Path("schemas/evidence.schema.json").read_text(encoding="utf-8")
    )
    generated_schema = json.loads(
        (tmp_path / "evidence.schema.json").read_text(encoding="utf-8")
    )

    assert committed_schema == generated_schema


def test_generated_schema_structurally_separates_fact_and_inference() -> None:
    schema = json.loads(
        Path("schemas/evidence.schema.json").read_text(encoding="utf-8")
    )

    assert len(schema["oneOf"]) == 2
    assert schema["discriminator"]["propertyName"] == "classification"
    assert schema["discriminator"]["mapping"] == {
        "FACT": "#/$defs/FactEvidenceRecord",
        "INFERENCE": "#/$defs/InferenceEvidenceRecord",
    }


def test_generated_schema_encodes_fact_constraints() -> None:
    schema = json.loads(
        Path("schemas/evidence.schema.json").read_text(encoding="utf-8")
    )
    fact_schema = schema["$defs"]["FactEvidenceRecord"]

    assert "source" in fact_schema["required"]
    assert fact_schema["properties"]["classification"]["const"] == "FACT"
    assert fact_schema["properties"]["based_on"]["maxItems"] == 0
    assert fact_schema["additionalProperties"] is False


def test_generated_schema_encodes_inference_constraints() -> None:
    schema = json.loads(
        Path("schemas/evidence.schema.json").read_text(encoding="utf-8")
    )
    inference_schema = schema["$defs"]["InferenceEvidenceRecord"]

    assert "based_on" in inference_schema["required"]
    assert "rationale" in inference_schema["required"]
    assert inference_schema["properties"]["classification"]["const"] == "INFERENCE"
    assert inference_schema["properties"]["source"]["type"] == "null"
    assert inference_schema["properties"]["based_on"]["minItems"] == 1
    assert inference_schema["properties"]["rationale"]["minLength"] == 1
    assert inference_schema["properties"]["rationale"]["pattern"] == r"\S"
    assert inference_schema["additionalProperties"] is False
