"""Niche Knowledge Pack contract for Phase 1 outputs."""

from __future__ import annotations

from enum import StrEnum
from math import isclose
from typing import Annotated, Iterable, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field
from pydantic import StringConstraints, model_validator

from outreach_mvp.models.evidence import EvidenceRecord, InferenceEvidenceRecord


NonEmptyStr = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, pattern=r"\S"),
]


class CommercialRelevance(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class Priority(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class ServiceTargetProfile(StrEnum):
    HEALTHY_HIGH_VALUE = "healthy_high_value"
    HEALTHY_MID_VALUE = "healthy_mid_value"
    STRUGGLING_VIABLE = "struggling_viable"


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SupportedFinding(_StrictModel):
    id: NonEmptyStr
    statement: NonEmptyStr
    evidence_ids: list[NonEmptyStr] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class PainPoint(_StrictModel):
    id: NonEmptyStr
    name: NonEmptyStr
    description: NonEmptyStr
    commercial_relevance: CommercialRelevance
    evidence_ids: list[NonEmptyStr] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class Signal(_StrictModel):
    id: NonEmptyStr
    name: NonEmptyStr
    description: NonEmptyStr
    evidence_ids: list[NonEmptyStr] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class ProspectProfile(_StrictModel):
    description: NonEmptyStr
    qualifying_signal_ids: list[NonEmptyStr]
    disqualifying_signal_ids: list[NonEmptyStr]
    recommended_service_opportunity_ids: list[NonEmptyStr]
    evidence_ids: list[NonEmptyStr] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class ProspectProfiles(_StrictModel):
    healthy_high_value: ProspectProfile
    healthy_mid_value: ProspectProfile
    struggling_viable: ProspectProfile
    reject: ProspectProfile


class ServiceOpportunity(_StrictModel):
    id: NonEmptyStr
    service_name: NonEmptyStr
    problem_ids: list[NonEmptyStr] = Field(min_length=1)
    target_profiles: list[ServiceTargetProfile] = Field(min_length=1)
    rationale: NonEmptyStr
    evidence_ids: list[NonEmptyStr] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class ScoringDimension(_StrictModel):
    id: NonEmptyStr
    name: NonEmptyStr
    description: NonEmptyStr
    weight: float = Field(ge=0.0, le=100.0)
    evidence_ids: list[NonEmptyStr] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class ScoringModel(_StrictModel):
    dimensions: list[ScoringDimension] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_dimensions(self) -> Self:
        _ensure_unique_ids(self.dimensions, "scoring dimension IDs")
        total_weight = sum(dimension.weight for dimension in self.dimensions)
        if not isclose(total_weight, 100.0, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError("scoring dimension weights must total 100")
        return self


class ResearchQuestion(_StrictModel):
    id: NonEmptyStr
    question: NonEmptyStr
    purpose: NonEmptyStr
    priority: Priority


class NicheKnowledgePack(_StrictModel):
    """Canonical structured output contract for Niche Intelligence."""

    schema_version: NonEmptyStr
    niche: NonEmptyStr
    geography: NonEmptyStr
    available_services: list[NonEmptyStr] = Field(min_length=1)
    generated_at: AwareDatetime
    business_model: list[SupportedFinding]
    industry_economics: list[SupportedFinding]
    customer_acquisition: list[SupportedFinding]
    common_pain_points: list[PainPoint]
    buying_signals: list[Signal]
    negative_signals: list[Signal]
    timing_signals: list[Signal]
    prospect_profiles: ProspectProfiles
    service_opportunities: list[ServiceOpportunity]
    scoring_model: ScoringModel
    research_questions: list[ResearchQuestion]
    source_evidence: list[EvidenceRecord] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_pack_references(self) -> Self:
        _ensure_unique_normalized_values(
            self.available_services,
            "available_services values",
        )

        evidence_ids = _ensure_unique_ids(self.source_evidence, "evidence IDs")
        pain_point_ids = _ensure_unique_ids(self.common_pain_points, "pain point IDs")
        service_ids = _ensure_unique_ids(
            self.service_opportunities,
            "service opportunity IDs",
        )
        _ensure_unique_ids(
            [*self.buying_signals, *self.negative_signals, *self.timing_signals],
            "signal IDs",
        )
        _ensure_unique_ids(self.research_questions, "research question IDs")

        self._validate_source_evidence_references(evidence_ids)
        self._validate_evidence_references(evidence_ids)
        self._validate_service_problem_references(pain_point_ids)
        self._validate_profile_references(service_ids)
        return self

    def _validate_source_evidence_references(self, evidence_ids: set[str]) -> None:
        for record in self.source_evidence:
            if isinstance(record, InferenceEvidenceRecord):
                _ensure_known_ids(
                    record.based_on,
                    evidence_ids,
                    f"source_evidence.{record.id}.based_on",
                )
                if record.id in record.based_on:
                    raise ValueError(
                        f"source_evidence.{record.id}.based_on must not "
                        "reference itself"
                    )

    def _validate_evidence_references(self, evidence_ids: set[str]) -> None:
        evidence_reference_owners: list[tuple[str, Iterable[str]]] = [
            *[
                (f"business_model.{finding.id}", finding.evidence_ids)
                for finding in self.business_model
            ],
            *[
                (f"industry_economics.{finding.id}", finding.evidence_ids)
                for finding in self.industry_economics
            ],
            *[
                (f"customer_acquisition.{finding.id}", finding.evidence_ids)
                for finding in self.customer_acquisition
            ],
            *[
                (f"common_pain_points.{pain.id}", pain.evidence_ids)
                for pain in self.common_pain_points
            ],
            *[
                (f"buying_signals.{signal.id}", signal.evidence_ids)
                for signal in self.buying_signals
            ],
            *[
                (f"negative_signals.{signal.id}", signal.evidence_ids)
                for signal in self.negative_signals
            ],
            *[
                (f"timing_signals.{signal.id}", signal.evidence_ids)
                for signal in self.timing_signals
            ],
            (
                "prospect_profiles.healthy_high_value",
                self.prospect_profiles.healthy_high_value.evidence_ids,
            ),
            (
                "prospect_profiles.healthy_mid_value",
                self.prospect_profiles.healthy_mid_value.evidence_ids,
            ),
            (
                "prospect_profiles.struggling_viable",
                self.prospect_profiles.struggling_viable.evidence_ids,
            ),
            ("prospect_profiles.reject", self.prospect_profiles.reject.evidence_ids),
            *[
                (f"service_opportunities.{service.id}", service.evidence_ids)
                for service in self.service_opportunities
            ],
            *[
                (f"scoring_model.dimensions.{dimension.id}", dimension.evidence_ids)
                for dimension in self.scoring_model.dimensions
            ],
        ]

        for owner, referenced_ids in evidence_reference_owners:
            _ensure_known_ids(referenced_ids, evidence_ids, f"{owner}.evidence_ids")

    def _validate_service_problem_references(self, pain_point_ids: set[str]) -> None:
        for service in self.service_opportunities:
            _ensure_known_ids(
                service.problem_ids,
                pain_point_ids,
                f"service_opportunities.{service.id}.problem_ids",
            )

    def _validate_profile_references(self, service_ids: set[str]) -> None:
        signal_ids = {
            signal.id
            for collection in (
                self.buying_signals,
                self.negative_signals,
                self.timing_signals,
            )
            for signal in collection
        }
        for profile_name, profile in _profile_items(self.prospect_profiles):
            _ensure_known_ids(
                profile.recommended_service_opportunity_ids,
                service_ids,
                f"prospect_profiles.{profile_name}.recommended_service_opportunity_ids",
            )
            _ensure_known_ids(
                profile.qualifying_signal_ids,
                signal_ids,
                f"prospect_profiles.{profile_name}.qualifying_signal_ids",
            )
            _ensure_known_ids(
                profile.disqualifying_signal_ids,
                signal_ids,
                f"prospect_profiles.{profile_name}.disqualifying_signal_ids",
            )


def _profile_items(profiles: ProspectProfiles) -> list[tuple[str, ProspectProfile]]:
    return [
        ("healthy_high_value", profiles.healthy_high_value),
        ("healthy_mid_value", profiles.healthy_mid_value),
        ("struggling_viable", profiles.struggling_viable),
        ("reject", profiles.reject),
    ]


def _ensure_unique_ids(items: Iterable[object], label: str) -> set[str]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for item in items:
        item_id = getattr(item, "id")
        if item_id in seen:
            duplicates.add(item_id)
        seen.add(item_id)
    if duplicates:
        raise ValueError(f"duplicate {label}: {sorted(duplicates)}")
    return seen


def _ensure_unique_normalized_values(values: Iterable[str], label: str) -> None:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        normalized = " ".join(value.casefold().split())
        if normalized in seen:
            duplicates.add(value)
        seen.add(normalized)
    if duplicates:
        raise ValueError(f"duplicate {label}: {sorted(duplicates)}")


def _ensure_known_ids(
    referenced_ids: Iterable[str],
    known_ids: set[str],
    label: str,
) -> None:
    unknown = sorted({item_id for item_id in referenced_ids if item_id not in known_ids})
    if unknown:
        raise ValueError(f"{label} contains unknown IDs: {unknown}")
