"""Local campaign and prospect contracts. Unknown facts remain absent."""

from datetime import datetime, timezone
from hashlib import sha256
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, AwareDatetime, AnyHttpUrl, model_validator

from outreach_mvp.models.evidence import FactEvidenceRecord
from outreach_mvp.niche_intelligence.contract import NicheIntelligenceRequest
from outreach_mvp.research.contract import NonEmptyStr


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def stable_id(kind: str, *parts: str) -> str:
    import json
    return kind + "_" + sha256(json.dumps([kind, *parts], ensure_ascii=False).encode()).hexdigest()[:24]


def domain_of(url: str) -> str:
    return (urlsplit(url).hostname or "").lower().removeprefix("www.").rstrip(".")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CampaignRequest(NicheIntelligenceRequest):
    name: NonEmptyStr
    discovery_target: int = Field(default=250, ge=1, le=350)
    shortlist_target: int = Field(default=40, ge=1, le=50)
    discovery_locations: list[NonEmptyStr] = Field(default_factory=list, max_length=40)


class Campaign(StrictModel):
    id: NonEmptyStr
    request: CampaignRequest
    niche_run_id: str | None = None
    state: Literal["pending", "running", "paused", "review", "failed"] = "pending"
    stage: NonEmptyStr = "Niche Intelligence"
    issues: list[str] = Field(default_factory=list)
    auto_run: bool = False
    next_run_at: AwareDatetime | None = None
    created_at: AwareDatetime
    updated_at: AwareDatetime


class Contact(StrictModel):
    kind: Literal["email", "phone", "person"]
    value: NonEmptyStr
    evidence_id: NonEmptyStr


class ScoreComponent(StrictModel):
    name: NonEmptyStr
    value: float = Field(ge=0, le=1)
    weight: float = Field(ge=0, le=100)
    reason: NonEmptyStr
    evidence_ids: list[NonEmptyStr] = Field(default_factory=list)


class Prospect(StrictModel):
    id: NonEmptyStr
    campaign_id: NonEmptyStr
    name: NonEmptyStr
    website: AnyHttpUrl
    domain: NonEmptyStr
    geography: str | None = None
    category: str | None = None
    contacts: list[Contact] = Field(default_factory=list)
    evidence: list[FactEvidenceRecord] = Field(default_factory=list)
    identity_verified: bool = False
    discovered_at: AwareDatetime
    qualification: Literal["new", "qualified", "hold", "reject"] = "new"
    profile: Literal["healthy_high_value", "healthy_mid_value", "struggling_viable", "reject"] = "healthy_mid_value"
    score: float = Field(default=0, ge=0, le=100)
    reasons: list[str] = Field(default_factory=list)
    score_components: list[ScoreComponent] = Field(default_factory=list)
    audit_status: Literal["pending", "complete", "insufficient_evidence", "failed"] = "pending"
    suppressed: bool = False

    @model_validator(mode="after")
    def integrity(self):
        if self.domain != domain_of(str(self.website)):
            raise ValueError("Prospect domain must match website")
        evidence = {fact.id: fact for fact in self.evidence}
        if len(evidence) != len(self.evidence):
            raise ValueError("Duplicate prospect evidence IDs")
        if any(domain_of(str(f.source.url)) != self.domain for f in self.evidence):
            raise ValueError("Prospect evidence must come from its own website")
        for contact in self.contacts:
            fact = evidence.get(contact.evidence_id)
            if fact is None or contact.value not in fact.source.evidence_text:
                raise ValueError("Contact must be present in its source evidence")
        for component in self.score_components:
            if not set(component.evidence_ids).issubset(evidence):
                raise ValueError("Score evidence must belong to prospect")
        return self


class DiscoveryResult(StrictModel):
    prospects: list[Prospect]
    queries_attempted: int = Field(ge=0)
    pages_attempted: int = Field(ge=0)
    target: int = Field(ge=1, le=350)
    issues: list[str] = Field(default_factory=list)
