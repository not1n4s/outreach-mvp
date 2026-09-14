"""Public website discovery with grounded contact extraction and domain deduplication."""

from html.parser import HTMLParser
import json
import re
from typing import Protocol, Callable
from urllib.parse import urljoin, urlsplit, unquote

from outreach_mvp.campaigns.contract import (
    Campaign, Contact, DiscoveryResult, Prospect, domain_of, stable_id,
)
from outreach_mvp.models.evidence import FactEvidenceRecord, SourceEvidence
from outreach_mvp.research.contract import SearchProvider, SearchRequest, PageFetcher, RetrievedPage
from outreach_mvp.research.extraction import BasicContentExtractor, ContentExtractionError
from outreach_mvp.research.fetcher import ResearchAcquisitionError


class BusinessDiscovery(Protocol):
    def discover(self, campaign: Campaign, *, on_prospect: Callable[[Prospect], None] | None = None,
                 should_stop: Callable[[], bool] | None = None) -> DiscoveryResult: ...


EMAIL = re.compile(r"(?<![\w.+-])[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
DIRECTORIES = {"yelp.com", "facebook.com", "linkedin.com", "yellowpages.com", "angi.com", "bbb.org", "tripadvisor.com", "google.com", "mapquest.com", "indeed.com", "wikipedia.org"}


class PageDetails(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.jsonld = []
        self._script = False
        self._parts = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a" and attrs.get("href"):
            self.links.append(attrs["href"])
        if tag == "script":
            self._script = attrs.get("type", "").lower() == "application/ld+json"
            self._parts = []

    def handle_data(self, data):
        if self._script:
            self._parts.append(data)

    def handle_endtag(self, tag):
        if tag == "script" and self._script:
            self.jsonld.append("".join(self._parts))
            self._script = False


def source_fact(page: RetrievedPage, label: str, quote: str, source_type: str = "business_website") -> FactEvidenceRecord:
    return FactEvidenceRecord(
        id=stable_id("business_fact", str(page.final_url), label, quote), classification="FACT",
        claim=f"The business website states ({label}): {quote}", confidence=1,
        source=SourceEvidence(url=page.final_url, source_type=source_type,
                              retrieved_at=page.retrieved_at, evidence_text=quote),
    )


def _objects(value):
    if isinstance(value, list):
        for item in value:
            yield from _objects(item)
    elif isinstance(value, dict):
        yield value
        yield from _objects(value.get("@graph", []))


def prospect_from_page(campaign: Campaign, page: RetrievedPage) -> Prospect | None:
    document = BasicContentExtractor().extract(page)
    details = PageDetails()
    details.feed(page.body)
    domain = domain_of(str(page.final_url))
    if any(domain == d or domain.endswith("." + d) for d in DIRECTORIES):
        return None
    evidence = []
    name = None
    category = None
    geography = None
    verified = False
    for raw in details.jsonld:
        try:
            items = list(_objects(json.loads(raw)))
        except (ValueError, RecursionError):
            continue
        for obj in items:
            kinds = obj.get("@type", [])
            kinds = [kinds] if isinstance(kinds, str) else kinds
            if not isinstance(kinds, list) or not isinstance(obj.get("name"), str):
                continue
            if not any(k in ("Organization", "LocalBusiness", "Corporation") or k.endswith(("Business", "Store", "Clinic", "Service")) for k in kinds if isinstance(k, str)):
                continue
            if obj.get("url") and (not isinstance(obj["url"], str) or domain_of(obj["url"]) != domain):
                continue
            name = obj["name"].strip()
            if not name or obj["name"] not in raw:
                continue
            evidence.append(source_fact(page, "business identity", raw, "business_structured_data"))
            verified = True
            category = ", ".join(k for k in kinds if isinstance(k, str))
            address = obj.get("address")
            if isinstance(address, dict):
                geography = ", ".join(address[k] for k in ("addressLocality", "addressRegion", "addressCountry") if isinstance(address.get(k), str)) or None
            break
        if verified:
            break
    if not name:
        if not document.title:
            return None
        name = document.title
        evidence.append(source_fact(page, "page title", name))
    contacts = []
    # Values are copied from visible text or explicit contact links; never guessed.
    for match in EMAIL.finditer(document.text):
        value = match.group()
        if value.lower().endswith((".png", ".jpg", ".webp")):
            continue
        fact = source_fact(page, "published email", value)
        evidence.append(fact)
        contacts.append(Contact(kind="email", value=value, evidence_id=fact.id))
    for href in details.links:
        kind = "email" if href.lower().startswith("mailto:") else "phone" if href.lower().startswith("tel:") else None
        if kind is None:
            continue
        value = unquote(href.split(":", 1)[1].split("?", 1)[0]).strip()
        if not value or (kind == "email" and EMAIL.fullmatch(value) is None):
            continue
        fact = source_fact(page, "published " + kind, value, "business_contact_link")
        evidence.append(fact)
        contacts.append(Contact(kind=kind, value=value, evidence_id=fact.id))
    # Preserve a bounded visible excerpt for later cheap qualification, not a claimed diagnosis.
    evidence.append(source_fact(page, "visible page excerpt", document.text[:4000]))
    return Prospect(id=stable_id("prospect", campaign.id, domain), campaign_id=campaign.id,
                    name=name, website=page.final_url, domain=domain, geography=geography,
                    category=category, identity_verified=verified, contacts=list({(c.kind, c.value): c for c in contacts}.values()),
                    evidence=list({f.id: f for f in evidence}.values()), discovered_at=page.retrieved_at)


class SequentialBusinessDiscovery:
    def __init__(self, *, search: SearchProvider, fetcher: PageFetcher, max_queries: int = 80, max_pages: int = 1000):
        if not 1 <= max_queries <= 120 or not 1 <= max_pages <= 1500:
            raise ValueError("Discovery budgets out of range")
        self.search, self.fetcher = search, fetcher
        self.max_queries, self.max_pages = max_queries, max_pages

    def discover(self, campaign, *, on_prospect=None, should_stop=None):
        request = campaign.request
        locations = request.discovery_locations or [request.geography]
        suffixes = ["official website", "contact", "services", "locally owned", "family owned", "appointments", "locations", "request quote", "near me", "company", "reviews", "about us"]
        queries = [f'{request.niche} {location} {suffix}' for suffix in suffixes for location in locations]
        found, seen, issues = {}, set(), []
        queries_attempted = pages_attempted = 0
        for query in queries[:self.max_queries]:
            if len(found) >= request.discovery_target or pages_attempted >= self.max_pages or (should_stop and should_stop()):
                break
            queries_attempted += 1
            try:
                results = self.search.search(SearchRequest(query=query, max_results=50))
            except ResearchAcquisitionError:
                issues.append("A discovery search failed; no results fabricated.")
                continue
            for result in results:
                domain = domain_of(str(result.url))
                if domain in seen or any(domain == d or domain.endswith("." + d) for d in DIRECTORIES):
                    continue
                if len(found) >= request.discovery_target or pages_attempted >= self.max_pages or (should_stop and should_stop()):
                    break
                seen.add(domain)
                pages_attempted += 1
                try:
                    prospect = prospect_from_page(campaign, self.fetcher.fetch(str(result.url)))
                except (ResearchAcquisitionError, ContentExtractionError):
                    issues.append("A business page could not be retrieved or extracted.")
                    continue
                if prospect is None or prospect.domain in found:
                    continue
                found[prospect.domain] = prospect
                if on_prospect:
                    on_prospect(prospect)
        if len(found) < request.discovery_target:
            issues.append(f"Discovery shortfall: {len(found)} of {request.discovery_target} requested businesses found.")
        return DiscoveryResult(prospects=list(found.values()), target=request.discovery_target,
                               queries_attempted=queries_attempted, pages_attempted=pages_attempted,
                               issues=list(dict.fromkeys(issues)))
