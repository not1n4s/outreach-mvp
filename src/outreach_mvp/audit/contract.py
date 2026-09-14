"""Audits never substitute niche-level intelligence for prospect evidence."""

from typing import Literal
from pydantic import Field, AwareDatetime, model_validator
from outreach_mvp.campaigns.contract import StrictModel, NonEmptyStr, domain_of
from outreach_mvp.models.evidence import FactEvidenceRecord


class AuditError(Exception):
    """Sanitized audit error."""


class Opportunity(StrictModel):
    id: NonEmptyStr
    prospect_id: NonEmptyStr
    classification: Literal["INFERENCE"] = "INFERENCE"
    pain: NonEmptyStr
    rationale: NonEmptyStr
    service: NonEmptyStr
    evidence_ids: list[NonEmptyStr] = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    commercial_significance: float = Field(ge=0, le=100)
    service_fit: float = Field(ge=0, le=100)


class ProspectAudit(StrictModel):
    prospect_id: NonEmptyStr
    campaign_id: NonEmptyStr
    domain: NonEmptyStr
    available_services: list[NonEmptyStr] = Field(min_length=1)
    status: Literal["complete", "insufficient_evidence", "failed"]
    facts: list[FactEvidenceRecord]
    opportunities: list[Opportunity] = Field(default_factory=list, max_length=3)
    pages_inspected: list[str] = Field(default_factory=list, max_length=6)
    issues: list[str] = Field(default_factory=list)
    created_at: AwareDatetime

    @model_validator(mode="after")
    def integrity(self):
        facts = {f.id: f for f in self.facts}
        if len(facts) != len(self.facts) or any(domain_of(str(f.source.url)) != self.domain for f in self.facts):
            raise ValueError("Audit evidence must have unique IDs and belong to prospect")
        if self.status != "complete" and self.opportunities:
            raise ValueError("Incomplete audit cannot supply opportunities")
        if len({o.id for o in self.opportunities}) != len(self.opportunities):
            raise ValueError("Duplicate opportunity IDs")
        for item in self.opportunities:
            if item.prospect_id != self.prospect_id or not set(item.evidence_ids).issubset(facts):
                raise ValueError("Opportunity references foreign or missing prospect evidence")
            if item.service not in self.available_services:
                raise ValueError("Opportunity service is not available")
        return self
