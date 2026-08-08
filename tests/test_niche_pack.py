from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from pydantic import ValidationError
import pytest

from outreach_mvp.models.niche_pack import (
    CommercialRelevance,
    NicheKnowledgePack,
    ScoringModel,
)


GENERATED_AT = datetime(2026, 8, 9, 10, 30, tzinfo=timezone.utc)
RETRIEVED_AT = "2026-08-09T10:00:00Z"


def evidence_record(record_id: str, claim: str) -> dict:
    return {
        "id": record_id,
        "classification": "FACT",
        "claim": claim,
        "source": {
            "url": f"https://example.com/synthetic/{record_id}",
            "source_type": "synthetic_test_fixture",
            "retrieved_at": RETRIEVED_AT,
            "evidence_text": f"Synthetic support for {claim}",
        },
        "based_on": [],
        "rationale": None,
        "confidence": 0.9,
    }


def inference_evidence_record(
    record_id: str,
    based_on: list[str],
    claim: str = "Synthetic inferred claim",
) -> dict:
    return {
        "id": record_id,
        "classification": "INFERENCE",
        "claim": claim,
        "source": None,
        "based_on": based_on,
        "rationale": "Synthetic rationale based on referenced evidence.",
        "confidence": 0.7,
    }


def finding(finding_id: str, statement: str, evidence_id: str = "ev_1") -> dict:
    return {
        "id": finding_id,
        "statement": statement,
        "evidence_ids": [evidence_id],
        "confidence": 0.82,
    }


def pain_point(
    pain_id: str,
    name: str,
    description: str,
    evidence_id: str = "ev_4",
) -> dict:
    return {
        "id": pain_id,
        "name": name,
        "description": description,
        "commercial_relevance": CommercialRelevance.HIGH,
        "evidence_ids": [evidence_id],
        "confidence": 0.8,
    }


def signal(signal_id: str, name: str, evidence_id: str) -> dict:
    return {
        "id": signal_id,
        "name": name,
        "description": f"{name} appears in the synthetic fixture.",
        "evidence_ids": [evidence_id],
        "confidence": 0.78,
    }


def service_opportunity(
    service_id: str,
    service_name: str,
    problem_id: str,
    target_profiles: list[str],
) -> dict:
    return {
        "id": service_id,
        "service_name": service_name,
        "problem_ids": [problem_id],
        "target_profiles": target_profiles,
        "rationale": "The service addresses the referenced pain point.",
        "evidence_ids": ["ev_7"],
        "confidence": 0.76,
    }


def scoring_dimension(
    dimension_id: str,
    name: str,
    weight: float,
    evidence_id: str = "ev_8",
) -> dict:
    return {
        "id": dimension_id,
        "name": name,
        "description": f"{name} is relevant for prioritization.",
        "weight": weight,
        "evidence_ids": [evidence_id],
        "confidence": 0.74,
    }


def prospect_profiles() -> dict:
    return {
        "healthy_high_value": {
            "description": "Established business with a high-value observable problem.",
            "qualifying_signal_ids": ["buying_1"],
            "disqualifying_signal_ids": ["negative_1"],
            "recommended_service_opportunity_ids": ["service_1"],
            "evidence_ids": ["ev_5"],
            "confidence": 0.81,
        },
        "healthy_mid_value": {
            "description": "Stable business with a moderate observable problem.",
            "qualifying_signal_ids": ["buying_1"],
            "disqualifying_signal_ids": [],
            "recommended_service_opportunity_ids": ["service_1"],
            "evidence_ids": ["ev_5"],
            "confidence": 0.77,
        },
        "struggling_viable": {
            "description": "Active but weak digital presence with evidence of life.",
            "qualifying_signal_ids": ["timing_1"],
            "disqualifying_signal_ids": ["negative_1"],
            "recommended_service_opportunity_ids": ["service_2"],
            "evidence_ids": ["ev_6"],
            "confidence": 0.73,
        },
        "reject": {
            "description": "Closed, irrelevant, unreachable, or commercially dead prospect.",
            "qualifying_signal_ids": ["negative_1"],
            "disqualifying_signal_ids": [],
            "recommended_service_opportunity_ids": [],
            "evidence_ids": ["ev_6"],
            "confidence": 0.71,
        },
    }


NICHE_VARIANTS = {
    "hvac": {
        "niche": "HVAC contractors",
        "geography": "Ohio",
        "available_services": ["AI receptionist", "Lead follow-up automation"],
        "pain": ("pain_1", "Missed emergency calls", "Phone-first lead capture can miss urgent requests."),
        "buying": ("buying_1", "Emergency service promoted"),
        "negative": ("negative_1", "Disconnected phone risk"),
        "timing": ("timing_1", "Seasonal demand approaching"),
        "services": [
            (
                "service_1",
                "AI receptionist",
                "pain_1",
                ["healthy_high_value", "healthy_mid_value"],
            ),
            (
                "service_2",
                "Lead follow-up automation",
                "pain_1",
                ["struggling_viable"],
            ),
        ],
        "dimensions": [
            ("dim_1", "Urgency", 35.0),
            ("dim_2", "Commercial fit", 40.0),
            ("dim_3", "Evidence confidence", 25.0),
        ],
    },
    "dental": {
        "niche": "Dental clinics",
        "geography": "Florida",
        "available_services": ["Appointment follow-up", "Website conversion cleanup"],
        "pain": ("pain_1", "Appointment leakage", "Weak follow-up can lose consultation requests."),
        "buying": ("buying_1", "Cosmetic service pages visible"),
        "negative": ("negative_1", "No current appointment path"),
        "timing": ("timing_1", "Recent review growth"),
        "services": [
            (
                "service_1",
                "Appointment follow-up",
                "pain_1",
                ["healthy_high_value", "healthy_mid_value"],
            ),
            (
                "service_2",
                "Website conversion cleanup",
                "pain_1",
                ["struggling_viable"],
            ),
        ],
        "dimensions": [
            ("dim_1", "Treatment value fit", 45.0),
            ("dim_2", "Scheduling friction", 35.0),
            ("dim_3", "Evidence confidence", 20.0),
        ],
    },
    "banquet": {
        "niche": "Banquet halls",
        "geography": "Texas",
        "available_services": ["Event inquiry automation", "Review workflow"],
        "pain": ("pain_1", "Slow event inquiry response", "Delayed replies can lose event bookings."),
        "buying": ("buying_1", "Wedding and corporate event pages visible"),
        "negative": ("negative_1", "Inactive venue profile"),
        "timing": ("timing_1", "Peak event season approaching"),
        "services": [
            (
                "service_1",
                "Event inquiry automation",
                "pain_1",
                ["healthy_high_value", "healthy_mid_value"],
            ),
            (
                "service_2",
                "Review workflow",
                "pain_1",
                ["struggling_viable"],
            ),
        ],
        "dimensions": [
            ("dim_1", "Event value fit", 40.0),
            ("dim_2", "Inquiry capture weakness", 40.0),
            ("dim_3", "Timing", 20.0),
        ],
    },
}


def pack_data(variant: str = "hvac", **overrides: object) -> dict:
    spec = NICHE_VARIANTS[variant]
    pain_id, pain_name, pain_description = spec["pain"]
    buying_id, buying_name = spec["buying"]
    negative_id, negative_name = spec["negative"]
    timing_id, timing_name = spec["timing"]

    data = {
        "schema_version": "0.1",
        "niche": spec["niche"],
        "geography": spec["geography"],
        "available_services": spec["available_services"],
        "generated_at": GENERATED_AT,
        "business_model": [
            finding("business_model_1", f"{spec['niche']} sell local services.", "ev_1")
        ],
        "industry_economics": [
            finding("economics_1", "Lead quality matters to commercial outcomes.", "ev_2")
        ],
        "customer_acquisition": [
            finding("acquisition_1", "Public web presence can influence inquiries.", "ev_3")
        ],
        "common_pain_points": [
            pain_point(pain_id, pain_name, pain_description, "ev_4")
        ],
        "buying_signals": [signal(buying_id, buying_name, "ev_5")],
        "negative_signals": [signal(negative_id, negative_name, "ev_6")],
        "timing_signals": [signal(timing_id, timing_name, "ev_7")],
        "prospect_profiles": prospect_profiles(),
        "service_opportunities": [
            service_opportunity(service_id, name, problem, targets)
            for service_id, name, problem, targets in spec["services"]
        ],
        "scoring_model": {
            "dimensions": [
                scoring_dimension(dimension_id, name, weight)
                for dimension_id, name, weight in spec["dimensions"]
            ]
        },
        "research_questions": [
            {
                "id": "question_1",
                "question": "Which public signals show current commercial activity?",
                "purpose": "Separate viable prospects from weak or dead records.",
                "priority": "HIGH",
            }
        ],
        "source_evidence": [
            evidence_record(f"ev_{index}", f"Synthetic claim {index}")
            for index in range(1, 9)
        ],
        "confidence": 0.79,
    }
    data.update(overrides)
    return deepcopy(data)


def assert_pack_valid(data: dict) -> NicheKnowledgePack:
    return NicheKnowledgePack.model_validate(data)


def assert_pack_invalid(data: dict) -> None:
    with pytest.raises(ValidationError):
        NicheKnowledgePack.model_validate(data)


def test_valid_complete_niche_knowledge_pack_passes() -> None:
    pack = assert_pack_valid(pack_data())

    assert pack.niche == "HVAC contractors"
    assert pack.prospect_profiles.struggling_viable.description


def test_hvac_shaped_example_validates() -> None:
    pack = assert_pack_valid(pack_data("hvac"))

    assert pack.common_pain_points[0].name == "Missed emergency calls"


def test_dental_clinic_shaped_example_validates_without_model_changes() -> None:
    pack = assert_pack_valid(pack_data("dental"))

    assert pack.niche == "Dental clinics"
    assert pack.scoring_model.dimensions[0].name == "Treatment value fit"


def test_banquet_hall_shaped_example_validates_without_model_changes() -> None:
    pack = assert_pack_valid(pack_data("banquet"))

    assert pack.niche == "Banquet halls"
    assert pack.service_opportunities[0].service_name == "Event inquiry automation"


def test_blank_niche_fails() -> None:
    assert_pack_invalid(pack_data(niche=" "))


def test_blank_geography_fails() -> None:
    assert_pack_invalid(pack_data(geography=" "))


def test_empty_available_services_fails() -> None:
    assert_pack_invalid(pack_data(available_services=[]))


def test_duplicate_available_services_fail() -> None:
    assert_pack_invalid(pack_data(available_services=["AI Receptionist", " ai  receptionist "]))


def test_naive_generated_at_fails() -> None:
    assert_pack_invalid(pack_data(generated_at=datetime(2026, 8, 9, 10, 30)))


def test_confidence_below_zero_fails() -> None:
    assert_pack_invalid(pack_data(confidence=-0.01))


def test_confidence_above_one_fails() -> None:
    assert_pack_invalid(pack_data(confidence=1.01))


def test_missing_source_evidence_fails() -> None:
    assert_pack_invalid(pack_data(source_evidence=[]))


def test_duplicate_evidence_ids_fail() -> None:
    data = pack_data()
    data["source_evidence"][1]["id"] = data["source_evidence"][0]["id"]

    assert_pack_invalid(data)


def test_finding_referencing_unknown_evidence_id_fails() -> None:
    data = pack_data()
    data["business_model"][0]["evidence_ids"] = ["ev_unknown"]

    assert_pack_invalid(data)


def test_pain_point_referencing_unknown_evidence_id_fails() -> None:
    data = pack_data()
    data["common_pain_points"][0]["evidence_ids"] = ["ev_unknown"]

    assert_pack_invalid(data)


def test_signal_referencing_unknown_evidence_id_fails() -> None:
    data = pack_data()
    data["buying_signals"][0]["evidence_ids"] = ["ev_unknown"]

    assert_pack_invalid(data)


def test_duplicate_signal_ids_within_one_collection_fail() -> None:
    data = pack_data()
    data["buying_signals"].append(deepcopy(data["buying_signals"][0]))

    assert_pack_invalid(data)


def test_duplicate_signal_id_across_buying_and_negative_fails() -> None:
    data = pack_data()
    data["negative_signals"][0]["id"] = data["buying_signals"][0]["id"]
    for profile in data["prospect_profiles"].values():
        profile["disqualifying_signal_ids"] = [
            data["buying_signals"][0]["id"]
            for _ in profile["disqualifying_signal_ids"]
        ]

    assert_pack_invalid(data)


def test_duplicate_signal_id_across_buying_and_timing_fails() -> None:
    data = pack_data()
    data["timing_signals"][0]["id"] = data["buying_signals"][0]["id"]
    data["prospect_profiles"]["struggling_viable"]["qualifying_signal_ids"] = [
        data["buying_signals"][0]["id"]
    ]

    assert_pack_invalid(data)


def test_distinct_signal_ids_across_all_signal_groups_pass() -> None:
    pack = assert_pack_valid(pack_data())

    signal_ids = {
        signal.id
        for collection in (
            pack.buying_signals,
            pack.negative_signals,
            pack.timing_signals,
        )
        for signal in collection
    }
    assert signal_ids == {"buying_1", "negative_1", "timing_1"}


def test_service_opportunity_referencing_unknown_evidence_id_fails() -> None:
    data = pack_data()
    data["service_opportunities"][0]["evidence_ids"] = ["ev_unknown"]

    assert_pack_invalid(data)


def test_scoring_dimension_referencing_unknown_evidence_id_fails() -> None:
    data = pack_data()
    data["scoring_model"]["dimensions"][0]["evidence_ids"] = ["ev_unknown"]

    assert_pack_invalid(data)


def test_inference_based_on_existing_fact_passes() -> None:
    data = pack_data()
    data["source_evidence"].append(
        inference_evidence_record("ev_inference_1", ["ev_1"])
    )

    pack = assert_pack_valid(data)

    assert pack.source_evidence[-1].id == "ev_inference_1"


def test_inference_based_on_existing_inference_passes() -> None:
    data = pack_data()
    data["source_evidence"].append(
        inference_evidence_record("ev_inference_1", ["ev_1"])
    )
    data["source_evidence"].append(
        inference_evidence_record("ev_inference_2", ["ev_inference_1"])
    )

    pack = assert_pack_valid(data)

    assert pack.source_evidence[-1].based_on == ["ev_inference_1"]


def test_inference_based_on_unknown_evidence_id_fails() -> None:
    data = pack_data()
    data["source_evidence"].append(
        inference_evidence_record("ev_inference_1", ["ev_unknown"])
    )

    assert_pack_invalid(data)


def test_inference_directly_based_on_its_own_id_fails() -> None:
    data = pack_data()
    data["source_evidence"].append(
        inference_evidence_record("ev_inference_1", ["ev_inference_1"])
    )

    assert_pack_invalid(data)


def test_duplicate_pain_point_ids_fail() -> None:
    data = pack_data()
    data["common_pain_points"].append(deepcopy(data["common_pain_points"][0]))

    assert_pack_invalid(data)


def test_duplicate_service_opportunity_ids_fail() -> None:
    data = pack_data()
    data["service_opportunities"][1]["id"] = data["service_opportunities"][0]["id"]

    assert_pack_invalid(data)


def test_duplicate_research_question_ids_fail() -> None:
    data = pack_data()
    data["research_questions"].append(deepcopy(data["research_questions"][0]))

    assert_pack_invalid(data)


def test_duplicate_scoring_dimension_ids_fail() -> None:
    data = pack_data()
    data["scoring_model"]["dimensions"][1]["id"] = data["scoring_model"]["dimensions"][0]["id"]

    assert_pack_invalid(data)


def test_service_opportunity_referencing_unknown_pain_point_fails() -> None:
    data = pack_data()
    data["service_opportunities"][0]["problem_ids"] = ["pain_unknown"]

    assert_pack_invalid(data)


def test_prospect_profile_referencing_unknown_service_opportunity_fails() -> None:
    data = pack_data()
    data["prospect_profiles"]["healthy_high_value"][
        "recommended_service_opportunity_ids"
    ] = ["service_unknown"]

    assert_pack_invalid(data)


def test_prospect_profile_referencing_unknown_signal_fails() -> None:
    data = pack_data()
    data["prospect_profiles"]["healthy_high_value"]["qualifying_signal_ids"] = [
        "signal_unknown"
    ]

    assert_pack_invalid(data)


def test_service_opportunity_targeting_reject_fails() -> None:
    data = pack_data()
    data["service_opportunities"][0]["target_profiles"] = ["reject"]

    assert_pack_invalid(data)


def test_scoring_weights_totaling_100_pass() -> None:
    model = ScoringModel.model_validate(
        {
            "dimensions": [
                scoring_dimension("dim_a", "Pain", 33.3333333),
                scoring_dimension("dim_b", "Fit", 33.3333333),
                scoring_dimension("dim_c", "Confidence", 33.3333334),
            ]
        }
    )

    assert len(model.dimensions) == 3


def test_scoring_weights_not_totaling_100_fail() -> None:
    with pytest.raises(ValidationError):
        ScoringModel.model_validate(
            {
                "dimensions": [
                    scoring_dimension("dim_a", "Pain", 40.0),
                    scoring_dimension("dim_b", "Fit", 40.0),
                ]
            }
        )


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("business_model", 0, "statement"), ""),
        (("common_pain_points", 0, "name"), " "),
        (("service_opportunities", 0, "rationale"), ""),
        (("research_questions", 0, "question"), " "),
    ],
)
def test_blank_required_strings_fail(path: tuple[object, ...], value: str) -> None:
    data = pack_data()
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value

    assert_pack_invalid(data)


def test_unknown_fields_are_rejected() -> None:
    assert_pack_invalid(pack_data(unexpected="not allowed"))


def test_schema_exporter_emits_both_schema_files(tmp_path) -> None:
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

    assert (tmp_path / "evidence.schema.json").exists()
    assert (tmp_path / "niche_knowledge_pack.schema.json").exists()
    assert "evidence.schema.json" in result.stdout
    assert "niche_knowledge_pack.schema.json" in result.stdout


def test_committed_niche_pack_schema_matches_model_generated_schema(tmp_path) -> None:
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
        Path("schemas/niche_knowledge_pack.schema.json").read_text(encoding="utf-8")
    )
    generated_schema = json.loads(
        (tmp_path / "niche_knowledge_pack.schema.json").read_text(encoding="utf-8")
    )

    assert committed_schema == generated_schema
