"""Deterministic screening hypotheses, separate from a prospect deep audit."""

import re
from typing import Protocol

from outreach_mvp.campaigns.contract import Campaign, Prospect, ScoreComponent


class ProspectQualifier(Protocol):
    def qualify(self, campaign: Campaign, prospects: list[Prospect]) -> list[Prospect]: ...


def terms(text: str) -> set[str]:
    return {word.rstrip("s") for word in re.findall(r"[a-z0-9]+", text.casefold()) if len(word) > 2 and word not in {"the", "and", "for", "with", "our"}}


class DeterministicProspectQualifier:
    """Scores are documented screening hypotheses, never assertions of revenue/health."""

    def qualify(self, campaign, prospects):
        ranked = []
        for original in prospects:
            p = original.model_copy(deep=True)
            if p.campaign_id != campaign.id:
                raise ValueError("Prospect belongs to a different campaign")
            quotes = [(f.id, f.source.evidence_text.casefold()) for f in p.evidence]
            corpus = " ".join(quote for _, quote in quotes)
            refs = [f.id for f in p.evidence]
            niche_terms = terms(campaign.request.niche)
            niche_match = bool(niche_terms) and len(terms(corpus) & niche_terms) / len(niche_terms) >= 0.5
            geo = campaign.request.geography.casefold()
            geo_refs = [fid for fid, quote in quotes if geo in quote]
            located = bool(geo_refs) or bool(p.geography and geo in p.geography.casefold())
            # Textual process cues establish fit for inspection, never prove an operational failure.
            service_terms = set().union(*(terms(s) for s in campaign.request.available_services))
            fit = bool(service_terms & terms(corpus))
            struggling = any(phrase in corpus for phrase in ("delayed response", "missed calls", "scheduling difficulty", "no callback"))
            closed = any(f"{p.name.casefold()} is {state}" in corpus for state in ("permanently closed", "no longer operating"))
            components = [
                ScoreComponent(name="Website identity", value=int(p.identity_verified), weight=20, reason="Structured business identity present" if p.identity_verified else "Business identity unverified", evidence_ids=refs[:1]),
                ScoreComponent(name="Geographic evidence", value=int(located), weight=20, reason="Target geography appears in source" if located else "Target geography not established", evidence_ids=geo_refs),
                ScoreComponent(name="Niche evidence", value=int(niche_match), weight=20, reason="Niche terms overlap source text; screening hypothesis" if niche_match else "Niche fit not established", evidence_ids=refs if niche_match else []),
                ScoreComponent(name="Contact accessibility", value=1 if any(c.kind == "email" for c in p.contacts) else .5 if p.contacts else 0, weight=15, reason="Published contacts only", evidence_ids=[c.evidence_id for c in p.contacts]),
                ScoreComponent(name="Web activity", value=int(bool(refs)), weight=10, reason="Website retrieved; not independent proof of business health", evidence_ids=refs),
                ScoreComponent(name="Service fit cue", value=int(fit), weight=10, reason="Service-related text warrants deep inspection" if fit else "Service fit requires audit", evidence_ids=refs if fit else []),
                ScoreComponent(name="Operational opportunity cue", value=int(struggling), weight=5, reason="Operational difficulty mentioned; audit attribution required" if struggling else "No explicit difficulty cue", evidence_ids=refs if struggling else []),
            ]
            p.score_components = components
            p.score = round(sum(c.value * c.weight for c in components), 2)
            p.reasons = [c.reason for c in components]
            p.profile = "struggling_viable" if struggling and p.identity_verified else "healthy_high_value" if p.score >= 85 else "healthy_mid_value"
            if closed or p.suppressed:
                p.qualification, p.profile = "reject", "reject"
                p.reasons.insert(0, "Explicit suppression or closure evidence")
            else:
                p.qualification = "qualified" if p.identity_verified and located and niche_match and p.score >= 55 else "hold"
            ranked.append(p)
        ranked.sort(key=lambda p: (-p.score, p.id))
        selected = 0
        for p in ranked:
            if p.qualification == "qualified":
                selected += 1
                if selected > campaign.request.shortlist_target:
                    p.qualification = "hold"
                    p.reasons.insert(0, "Outside bounded shortlist")
        return ranked
