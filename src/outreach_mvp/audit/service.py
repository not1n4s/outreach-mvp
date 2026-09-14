"""Bounded prospect-only page audit reusing existing extraction and verification."""

from typing import Protocol
from urllib.parse import urljoin, urlsplit

from outreach_mvp.audit.contract import AuditError, ProspectAudit
from outreach_mvp.campaigns.contract import domain_of, utc_now
from outreach_mvp.discovery.service import PageDetails, prospect_from_page
from outreach_mvp.intelligence.evidence_candidates import EvidenceCandidateExtractionError
from outreach_mvp.intelligence.verification import EvidenceVerificationError, VerificationVerdict
from outreach_mvp.intelligence.fact_promotion import DeterministicFactPromoter, FactPromotionError
from outreach_mvp.research.extraction import BasicContentExtractor, ContentExtractionError
from outreach_mvp.research.passages import BasicPassageSegmenter
from outreach_mvp.research.fetcher import ResearchAcquisitionError


class ProspectAuditor(Protocol):
    def audit(self, campaign, prospect) -> tuple[object, ProspectAudit]: ...


class SequentialProspectAuditor:
    def __init__(self, *, fetcher, extractor, verifier, analyzer, max_pages=3, max_passages=4):
        if not 1 <= max_pages <= 6 or not 1 <= max_passages <= 8:
            raise ValueError("Audit budgets out of range")
        self.fetcher, self.extractor, self.verifier, self.analyzer = fetcher, extractor, verifier, analyzer
        self.max_pages, self.max_passages = max_pages, max_passages

    def audit(self, campaign, prospect):
        if prospect.campaign_id != campaign.id or prospect.qualification != "qualified" or prospect.suppressed:
            raise AuditError("Prospect is not eligible for audit")
        prospect = prospect.model_copy(deep=True)
        urls, seen, pages, facts, issues = [str(prospect.website)], set(), [], {}, []
        all_evidence = {f.id: f for f in prospect.evidence}
        contacts = {(c.kind, c.value): c for c in prospect.contacts}
        passages_processed = 0
        while urls and len(seen) < self.max_pages:
            url = urls.pop(0)
            if url in seen:
                continue
            seen.add(url)
            try:
                page = self.fetcher.fetch(url)
                if domain_of(str(page.final_url)) != prospect.domain:
                    issues.append("Cross-domain redirect excluded from prospect audit.")
                    continue
                pages.append(str(page.final_url))
                details = PageDetails()
                details.feed(page.body)
                for link in details.links:
                    target = urljoin(str(page.final_url), link).split("#", 1)[0]
                    if urlsplit(target).scheme in {"http", "https"} and domain_of(target) == prospect.domain and any(
                        token in urlsplit(target).path.lower() for token in ("contact", "about", "service", "book", "schedule", "review", "faq")):
                        if target not in seen and target not in urls:
                            urls.append(target)
                enriched = prospect_from_page(campaign, page)
                if enriched:
                    all_evidence.update((f.id, f) for f in enriched.evidence)
                    contacts.update(((c.kind, c.value), c) for c in enriched.contacts)
                document = BasicContentExtractor().extract(page)
                for passage in BasicPassageSegmenter().segment(document):
                    if passages_processed >= self.max_passages:
                        break
                    passages_processed += 1
                    candidates = self.extractor.extract(passage)
                    verified = self.verifier.verify(passage, candidates)
                    by_id = {v.candidate_id: v for v in verified}
                    if len(by_id) != len(verified) or set(by_id) != {c.candidate_id for c in candidates}:
                        raise AuditError("Incomplete audit verification")
                    for candidate in candidates:
                        verification = by_id[candidate.candidate_id]
                        if verification.verdict is VerificationVerdict.SUPPORTED_FACT:
                            fact = DeterministicFactPromoter().promote(page, passage, candidate, verification)
                            facts[fact.id] = fact
            except (ResearchAcquisitionError, ContentExtractionError):
                issues.append("An audit page was unavailable.")
            except (EvidenceCandidateExtractionError, EvidenceVerificationError, FactPromotionError) as exc:
                raise AuditError("Prospect evidence analysis failed") from exc
        opportunities = self.analyzer.analyze(prospect, list(facts.values()), campaign.request.available_services) if facts else []
        status = "complete" if opportunities else "insufficient_evidence"
        audit = ProspectAudit(prospect_id=prospect.id, campaign_id=campaign.id, domain=prospect.domain,
            available_services=campaign.request.available_services, status=status, facts=list(facts.values()),
            opportunities=opportunities, pages_inspected=pages, issues=issues, created_at=utc_now())
        all_evidence.update(facts)
        prospect.evidence = list(all_evidence.values())
        prospect.contacts = list(contacts.values())
        prospect.audit_status = status
        return prospect, audit
