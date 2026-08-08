# OUTREACH MVP — Full Project Context & Decision Log
**Status:** Strategy agreed; ready to begin build  
**Date:** 8 August 2026  
**Primary objective:** Build a zero-new-cost AI-assisted sales intelligence and outreach system that can help generate the first **$10,000 in cumulative revenue**, then reinvest revenue into better data, models, APIs, infrastructure, and automation.

---

## 1. WHY THIS PROJECT EXISTS

The starting situation:

- The operator can build automations using **n8n**.
- Voice agents can be built using **Vapi**.
- Websites and application code can be produced with LLM assistance, ChatGPT, and Codex.
- Existing paid capabilities already available include ChatGPT/Codex.
- The intention is **not to invest more money before the first sale**.
- Previous manual email outreach has been inconsistent and has produced little or no response.
- The operator does not want to spend large amounts of manual time researching one company at a time when most cold prospects may never reply.
- The goal is to build an internal “service/sales agent” that continuously discovers, qualifies, researches, and helps contact likely prospects.

The core realization:

> The product is not “AI automation,” “n8n,” “Vapi,” or “websites.”  
> The product sold to businesses must solve a clear business problem such as missed leads, poor follow-up, weak web presence, bad conversion, scheduling friction, or another expensive operational weakness.

The internal system should therefore become a **sales intelligence and outreach pipeline**, not merely an email generator.

---

## 2. CORE COMMERCIAL PHILOSOPHY

### 2.1 Focus on one niche at a time
The system should work across many niches, but each campaign should target one clearly selected niche and geography.

Examples:
- HVAC
- dentists
- roofers
- banquet halls
- education consultants
- home services
- clinics
- legal/immigration firms
- other local high-value businesses

### 2.2 Do not manually research only 20 random businesses
The system should start with a **large raw pool**, then filter aggressively.

Typical first-batch model:

1. Discover **200–350 businesses**
2. Remove invalid/obviously poor-fit businesses
3. Apply niche-specific qualification
4. Return roughly **35–50 qualified candidates**
5. Deeply audit only those candidates
6. Contact perhaps **20–30 strongest final opportunities**, or another volume supported by the data

The exact counts can later change based on performance.

### 2.3 AI should decide who deserves attention and why
The valuable part is not generating an email. Email generation is easy.

The system’s main value is:

- Who should be contacted?
- Why are they worth contacting?
- What problem do they appear to have?
- What evidence supports that?
- What service fits them?
- How much can they plausibly buy?
- Why now?

---

## 3. THE “AI BRAIN” CONCEPT

The system should NOT have one manually programmed brain for HVAC, another for dentists, another for banquet halls, etc.

Instead, build **one reusable Niche Intelligence Engine**.

### Input
- niche
- geography
- services/capabilities available
- project constraints

### The engine must automatically learn enough about the chosen niche to create a structured **Niche Knowledge Pack**.

It should determine things such as:

- how the industry works
- typical business models
- common services
- approximate economics where public evidence exists
- customer value
- lead acquisition patterns
- sales cycle
- common technology
- operational problems
- marketing weaknesses
- high-value pains
- buying signals
- growth signals
- negative/rejection signals
- typical decision makers
- what kinds of offers are commercially sensible
- what business attributes should be inspected
- how prospects should be scored
- what exceptions may justify overriding simple rules

The system should reason within a structured framework in V1 rather than attempting unrestricted autonomous “general intelligence.”

---

## 4. BRAIN DESIGN: RULES + REASONING

V1 should use a hybrid approach.

### Hard rules handle obvious cases
Examples:
- permanently closed -> reject
- outside target geography -> reject
- duplicate business -> reject
- explicit unsubscribe -> never contact
- disconnected / obviously dead business -> reject

### AI handles ambiguity
Example:

A business may have only 42 reviews, which might normally appear small, but:
- 17 reviews were added in the last 90 days
- they are hiring
- they show multiple vehicles/technicians
- they advertise emergency service

The system should be able to conclude:
> Growing small business; worth investigating.

### Every decision must be explainable
Never output only:

`Score: 82`

Instead:

- score
- classification
- reasons
- supporting evidence
- confidence
- facts vs inferences

---

## 5. FACT VS INFERENCE POLICY

The system must distinguish:

### FACT
Something directly observed from a source.

Example:
> Website lists closing time as 6 PM.

### INFERENCE
A reasonable interpretation based on facts.

Example:
> After-hours lead capture may be weak.

### UNSUPPORTED CLAIM
Something not supported by evidence.

Example:
> You are losing $12,000 every month.

Unsupported claims should NOT be used.

Each important claim should ideally retain:
- claim
- source URL
- source type
- retrieval time
- supporting evidence text/snippet
- confidence
- classification: FACT / INFERENCE

---

## 6. WHO SHOULD WE TARGET?

A major discussion concerned whether to focus only on healthy businesses or also struggling businesses.

Final decision:

> Target both, but classify them differently and offer different services/pricing.

The best high-ticket target is generally:

> **A healthy business with an expensive, observable weakness.**

But struggling businesses should NOT be ignored if they are still commercially alive.

---

## 7. PROSPECT LANES / COMMERCIAL TIERS

### Tier A — Healthy + high-value problem
Examples:
- established
- meaningful customer volume
- many recent reviews
- running ads or showing growth
- high-ticket services
- obvious weakness in lead capture, follow-up, scheduling, website conversion, etc.
- decision maker reachable

Possible offer:
- premium automation
- AI receptionist / lead recovery
- larger website + automation build
- approximately $1,500–$3,000+ setup depending on scope
- possible recurring retainer

### Tier B — Healthy + smaller problem
Possible:
- mid-tier solution
- smaller automation
- focused conversion improvement

### Tier C / “Struggling but viable”
This was a deliberate strategic inclusion.

Signals might include:
- low or mediocre review count
- weak or outdated website
- no website
- poor Google presence
- bad communication-related reviews
- weak lead handling
- owner reachable
- business still demonstrably active

These prospects may receive a **smaller standardized rescue offer** rather than the same premium package.

Possible examples:
- simple website
- Google Business Profile cleanup
- lead form
- call/WhatsApp CTA
- review workflow
- basic automation
- analytics
- low-cost digital rescue package

Possible price idea discussed:
- perhaps $300–$800 one-time depending on scope
- exact pricing should remain flexible until real niche economics and delivery effort are known

### Tier D — Barely alive / dead
Reject.

Signals:
- phone disconnected
- last reviews/activity very old
- broken/dead site
- no current activity
- no signs of customers
- abandoned profiles
- no reachable decision maker

Important principle:

> We want businesses that are **struggling upward**, not businesses whose pulse must be checked.

---

## 8. KEY PROSPECT SCORING DIMENSIONS

The scoring model should eventually be niche-specific, but a generic initial framework should consider:

### Pain / Opportunity
Does the business have a visible problem we can solve?

Potential signals:
- outdated website
- no website
- poor mobile UX
- no booking
- broken form
- no clear CTA
- poor communication flow
- phone-only lead capture
- no after-hours mechanism
- no visible follow-up
- reviews mentioning missed calls / no callback / scheduling frustration
- weak Google presence
- bad review response process

### Financial / Commercial Value
Would fixing the problem materially matter?

Signals:
- high average transaction value
- expensive jobs
- recurring clients
- high-value leads
- multiple services
- multiple locations
- large service area
- paid acquisition
- financing offered

### Ability to Pay / Business Health
Does the company show evidence of enough commercial activity to buy?

Signals:
- recent reviews
- review volume
- active business profile
- active marketing
- several employees/team members
- multiple locations
- hiring
- paid ads
- meaningful search presence
- active social profiles
- current website
- current service activity

### Accessibility
Can the real decision maker be reached?

Signals:
- owner/founder name
- direct email
- contact form
- phone
- active LinkedIn
- owner responds publicly
- local/private decision making

### Timing / Observable Trigger
Why might the business consider action now?

Signals:
- recent negative reviews
- expansion
- new location
- hiring
- seasonal demand approaching
- new service launch
- increased advertising
- sudden review growth
- newly active marketing

### Solution Fit
Can our present capabilities genuinely solve the detected problem?

### Evidence Confidence
How much reliable evidence supports the decision?

---

## 9. EXAMPLE GENERIC SCORING FRAMEWORK

A possible early framework discussed:

- Pain: 25
- Financial value: 20
- Ability to pay: 20
- Accessibility: 15
- Timing / trigger: 20
- Total: 100

This is NOT permanently fixed.

The Niche Intelligence Engine should eventually generate niche-specific weights and thresholds.

Possible broad categories:
- 80–100: Priority A
- 70–79: Priority B
- 60–69: Secondary
- below 60: generally ignore/reject

Again, these thresholds are hypotheses until outreach data proves or disproves them.

---

## 10. REVIEWS: HOW TO USE THEM

Do not assume:
> fewer reviews = automatically better prospect

Review data can indicate:
- business size
- growth
- activity
- customer satisfaction
- specific operational problems

Particularly valuable complaint categories include:
- no answer
- no callback
- quote never received
- scheduling difficulty
- slow response
- communication failures

Less directly useful complaints might include:
- food quality
- technician personality
- product defect
unless the service being sold actually addresses those issues.

The system should classify review complaints into categories such as:
- communication
- response time
- scheduling
- missed calls
- follow-up
- pricing
- service quality
- staff behavior
- product quality
- other

Only relevant pain categories should materially increase opportunity scores.

---

## 11. “NO WEBSITE” BUSINESSES

No website is NOT universally positive or negative.

It depends on the offer.

For a:
- website rescue package
- Google visibility setup
- basic lead-generation system

“No website” can be a strong opportunity.

For a:
- $3,000 AI receptionist implementation

A no-website company may be too small or digitally immature.

Therefore:

> Qualification criteria must depend on the service/offer, not only the niche.

---

## 12. THE MASTER PIPELINE

The agreed logical pipeline:

```text
PROJECT CONFIG
(niche + geography + capabilities + zero-cost constraint)
        ↓
1. NICHE INTELLIGENCE ENGINE
        ↓
NICHE KNOWLEDGE PACK
        ↓
2. BUSINESS DISCOVERY ENGINE
        ↓
200–350 RAW BUSINESSES
        ↓
3. QUALIFICATION ENGINE
        ↓
35–50 SHORTLISTED BUSINESSES
        ↓
4. DEEP AUDIT ENGINE
        ↓
OPPORTUNITY CARDS / FINAL PRIORITIES
        ↓
5. OUTREACH ENGINE
        ↓
EMAIL + FOLLOW-UP + RESPONSE TRACKING
        ↓
6. LEARNING ENGINE
        ↓
UPDATE FUTURE TARGETING / SCORING
```

---

## 13. MODULE 1 — NICHE INTELLIGENCE ENGINE

### Input
- niche
- geography
- services/capabilities

### Process
1. Generate niche research questions
2. Search/find public evidence
3. retrieve relevant sources
4. extract useful facts
5. store evidence
6. synthesize industry knowledge
7. identify pain
8. identify buying signals
9. identify negative signals
10. identify timing signals
11. create prospect profiles
12. create offer-fit logic
13. create scoring model
14. output structured Niche Knowledge Pack

### Critical requirement
Switching from:
- HVAC Ohio
to
- dentists Florida
to
- banquet halls Texas

must NOT require modifying application code.

### Phase 1 acceptance test
Run at least 3 unrelated niches and confirm outputs are sensible and niche-specific.

---

## 14. NICHE KNOWLEDGE PACK

Conceptual structure:

```json
{
  "niche": "",
  "geography": "",
  "business_model": {},
  "industry_economics": {},
  "customer_acquisition": {},
  "common_pain_points": [],
  "buying_signals": [],
  "negative_signals": [],
  "timing_signals": [],
  "prospect_profiles": {
    "growth_business": {},
    "struggling_viable": {},
    "reject": {}
  },
  "service_opportunities": [],
  "scoring_model": {},
  "research_questions": [],
  "source_evidence": [],
  "confidence": {}
}
```

The exact schema will be designed during implementation.

---

## 15. MODULE 2 — BUSINESS DISCOVERY ENGINE

### Input
- Niche Knowledge Pack
- target geography
- desired raw prospect count, initially about 200–350

### Job
Generate relevant discovery searches and collect public business records.

Initial/basic fields may include:
- business name
- website
- phone
- city/location
- category
- rating
- review count
- opening hours
- public social profiles
- source URL
- other basic business signals

### Then
- normalize
- deduplicate
- reject invalid businesses
- reject obvious wrong categories
- reject closed businesses
- store raw discoveries

Do NOT spend deep research effort here.

---

## 16. MODULE 3 — QUALIFICATION ENGINE

Suggested sequence:

```text
~300 discovered
   ↓
hard validation
   ↓
~200 plausible
   ↓
basic enrichment / cheap checks
   ↓
~100 meaningful candidates
   ↓
AI/rule hybrid scoring
   ↓
~35–50 shortlist
```

Each selected candidate should have:
- classification
- total score
- component scores
- recommended offer class
- reasons
- evidence
- confidence

---

## 17. MODULE 4 — DEEP AUDIT ENGINE

Only deeply inspect shortlisted businesses.

Possible website pages:
- homepage
- about
- services
- contact
- booking
- pricing
- FAQ
- relevant landing pages

Look for:
- CTA quality
- booking/scheduling
- chat
- forms
- call dependence
- after-hours process
- service mix
- financing
- multiple locations
- team size signals
- website problems
- conversion problems
- lead capture
- technology already present
- public complaints relevant to our offer
- growth indicators
- ad/marketing signals where reliably detectable

The deep audit can change the original score.

Example:
- initially strong prospect
- audit finds they already use sophisticated AI receptionist
- downgrade/reject

Another:
- initially moderate prospect
- audit reveals paid ads + no after-hours capture
- upgrade substantially

Final email/contact decision should occur after audit.

---

## 18. OPPORTUNITY CARD

Desired conceptual output:

```text
BUSINESS:
ABC Heating

FINAL SCORE:
91/100

CLASS:
Healthy + High-Value Problem

WHY THEY FIT:
- established
- high-ticket services
- recent customer activity
- evidence of paid/active acquisition

OBSERVED PROBLEMS:
- no online scheduling
- phone-first conversion
- no visible after-hours capture

BEST OFFER:
24/7 AI Receptionist / Lead Recovery

PRIMARY ANGLE:
Capture and qualify after-hours callers

SECONDARY ANGLE:
Automatically follow up missed calls

DECISION MAKER:
[if found]

CONTACT:
[if found]

FACTS:
[...]

INFERENCES:
[...]

EVIDENCE CONFIDENCE:
High
```

---

## 19. MODULE 5 — OUTREACH ENGINE

The outreach engine should receive an Opportunity Card rather than raw company data.

Flow:

1. select offer
2. select angle
3. draft personalized message
4. ensure claims are evidence-backed
5. perform compliance/suppression checks
6. human review initially
7. send
8. schedule follow-up
9. capture response

Avoid fake personalization such as:
> “I was impressed by your commitment to excellence.”

Prefer real observations:
> “Your site promotes emergency service but appears to rely primarily on calls and a basic contact form.”

---

## 20. RESPONSE CATEGORIES

Possible reply classes:
- positive
- question
- objection
- not now
- not interested
- wrong person
- unsubscribe
- out of office
- unknown

Positive/important replies should be escalated to the human operator.

Do NOT let V1 autonomously negotiate and close material contracts.

---

## 21. MODULE 6 — LEARNING ENGINE

This is structurally important from day one, but advanced automation can come later.

Track:
- prospect attributes
- niche
- scores
- classification
- message angle
- offer
- price
- reply
- meeting
- sale
- revenue
- lost reason
- objection
- opt-out

Later calculate:
- reply rate by prospect type
- meeting rate
- close rate
- revenue per 100 prospects
- revenue by offer
- performance by score band
- performance by pain type
- performance by trigger
- average deal by business profile

Long-term:
> Market intelligence + our historical results -> better next-prospect decisions.

The strongest future “brain” improvement may come from the system’s OWN DATA, not merely from a better LLM.

---

## 22. ZERO-COST RULE

Until the first sale:

> **No new paid software, API, infrastructure, enrichment service, or subscription unless absolutely unavoidable and explicitly reconsidered.**

Already available:
- ChatGPT
- Codex
- computer
- internet
- n8n running via Docker

Preferred free/local building blocks:
- Python
- SQLite
- Playwright
- Git/GitHub
- existing n8n Docker instance

Deferred / optional:
- Ollama
- SearXNG
- other self-hosted/free components

If a desired feature requires payment:
1. ask whether the feature is necessary for first sale
2. determine whether it can be approximated
3. determine whether it can be run locally
4. determine whether a tiny step can remain manual temporarily
5. postpone paid solution until revenue if practical

---

## 23. OLLAMA DECISION

Ollama is **not required immediately**.

Reason:
- n8n orchestrates workflows but does not supply reasoning itself
- eventually an automated workflow needs an LLM
- ChatGPT/Codex subscriptions are not assumed to provide a free runtime API to n8n
- a local LLM may later be a $0 runtime option

Current decision:
> **Defer Ollama until a runtime reasoning step actually requires it.**

Initially:
- ChatGPT can act as the high-quality reference intelligence model during development/testing
- Codex builds the system
- n8n orchestrates
- deterministic code handles what it can

When automated runtime reasoning is needed:
- test a local model/Ollama
- compare it against reference outputs
- use it only if quality is sufficient

Do not force local AI merely because it is free.

---

## 24. N8N ROLE

The user already runs **n8n via Docker**.

Keep that setup.

n8n should be the **orchestrator**, not the entire application.

Good n8n responsibilities:
- trigger workflows
- schedule jobs
- pass data between components
- invoke Python
- later invoke LLM provider
- retries
- status transitions
- notifications
- send/receive email integrations
- human approval workflow

Avoid:
- giant monolithic workflow
- core business logic buried in dozens of Code nodes
- prompts duplicated everywhere
- unmaintainable workflow spaghetti

Heavy/business logic should live in version-controlled code.

---

## 25. CHATGPT ROLE

ChatGPT is the:
- product architect
- strategy partner
- commercial logic reviewer
- PRD maintainer
- niche/scoring reviewer
- test-output evaluator
- debugging partner
- prompt/system-design partner
- analysis layer for results

ChatGPT should NOT be required as an always-open runtime dependency for the automated system.

---

## 26. CODEX ROLE

Codex is the implementation engineer.

Do NOT give Codex:
> “Build the entire AI outreach system.”

Instead break work into explicit, tested tasks.

Each Codex task should ideally include:
- objective
- relevant PRD requirement
- input
- output
- data schema
- acceptance criteria
- tests required
- allowed files to change
- files/components not to touch

Suggested permanent `AGENTS.md` principles:

1. Read PRD before architectural changes.
2. Never introduce a paid external dependency without explicit approval.
3. Prefer local/open-source components.
4. Keep external providers behind adapters/interfaces.
5. Business logic belongs in code, not n8n.
6. AI outputs must follow structured schemas.
7. Never silently invent evidence.
8. Preserve FACT vs INFERENCE.
9. Every score must be explainable.
10. External calls require timeouts/retries/error handling/logging.
11. Never expose credentials.
12. Add tests.
13. Do not build UI unless requested.
14. Do not modify unrelated modules.
15. Keep components replaceable.

---

## 27. INITIAL APPLICATION STRUCTURE

Suggested repository:

```text
outreach-mvp/
│
├── README.md
├── docker-compose.yml
├── .env.example
├── .gitignore
│
├── docs/
│   ├── PRD.md
│   ├── ARCHITECTURE.md
│   ├── DATA_MODEL.md
│   ├── SCORING.md
│   ├── OUTREACH_POLICY.md
│   └── DECISIONS.md
│
├── app/
│   ├── config/
│   ├── database/
│   ├── models/
│   ├── niche_intelligence/
│   ├── discovery/
│   ├── qualification/
│   ├── audit/
│   ├── outreach/
│   └── learning/
│
├── prompts/
│   ├── niche_research/
│   ├── qualification/
│   ├── audit/
│   └── outreach/
│
├── schemas/
│   ├── niche_pack.json
│   ├── prospect.json
│   ├── evidence.json
│   ├── score.json
│   └── opportunity.json
│
├── workflows/
│   └── n8n/
│
├── scripts/
├── tests/
│
└── data/
    ├── outreach.db
    ├── exports/
    └── cache/
```

This is a starting proposal and may be changed if Codex/implementation evidence shows a better structure.

---

## 28. DATABASE APPROACH

Use **SQLite initially**.

Avoid unnecessary infrastructure such as:
- PostgreSQL
- Redis
- vector database
- graph database
unless a genuine requirement later appears.

Potential tables:

```text
projects
niches
niche_sources
niche_findings
niche_packs

businesses
business_sources
business_evidence

qualification_scores
audit_results
opportunities

contacts

campaigns
messages
responses

suppression_list

outcomes
system_feedback
```

---

## 29. N8N WORKFLOW MAP

Suggested separate workflows:

```text
WF-001 Project Intake

WF-010 Niche Research Start
WF-011 Search Niche Sources
WF-012 Fetch Niche Sources
WF-013 Build Niche Pack

WF-020 Generate Discovery Queries
WF-021 Discover Businesses
WF-022 Normalize Businesses
WF-023 Deduplicate Businesses

WF-030 Basic Qualification
WF-031 AI Qualification
WF-032 Create Shortlist

WF-040 Website Audit
WF-041 Evidence Extraction
WF-042 Opportunity Analysis

WF-050 Prepare Outreach
WF-051 Human Approval
WF-052 Send Outreach
WF-053 Schedule Follow-up

WF-060 Read Responses
WF-061 Classify Response
WF-062 Escalate Lead

WF-070 Record Outcome
WF-071 Performance Analysis
```

Do not build them all at once.

---

## 30. PHASE PLAN

### PHASE 0 — Foundation
- repository
- docs
- config
- SQLite
- Python environment
- Playwright
- tests
- logging
- n8n integration conventions
- no unnecessary infrastructure

Success:
> local project runs cleanly and survives restart.

### PHASE 1 — Niche Intelligence Engine
Build first.

Success:
> Input any niche + geography + available services and receive a structured, evidence-backed Niche Knowledge Pack.

Test against at least:
- HVAC Ohio
- dental clinics Florida
- banquet halls Texas

No code changes between tests.

### PHASE 2 — Business Discovery
Only after Phase 1 works.

### PHASE 3 — Qualification

### PHASE 4 — Deep Audit

### PHASE 5 — Outreach

### PHASE 6 — Reply handling

### PHASE 7 — Learning/performance analysis

---

## 31. VAPI DECISION

Vapi is **not part of the core first build**.

Possible later use:
- demonstrate AI receptionist to prospects
- inbound/outbound qualification in niches where calls matter
- follow-up after interest
- actual client delivery

Do not introduce it into prospect discovery merely because it is available.

---

## 32. OUTREACH VOLUME PHILOSOPHY

Initial goal discussed:
- roughly 20 high-quality businesses/day may be reasonable
- but those 20 should emerge from a much larger filtered pool
- do not equate “20/day” with “find 20 random companies”

Quality and justified targeting matter more than raw sending volume.

---

## 33. COMMERCIAL LEARNING PHILOSOPHY

Initial scoring weights are hypotheses.

After sufficient outreach, the system should compare attributes with outcomes.

Example hypothetical future insight:

```text
No website:
High reply rate
Low average sale

100+ reviews + operational issue:
Moderate reply rate
High average sale

Missed-call complaint:
Very high meeting rate

No chatbot:
Little predictive value
```

Then targeting/scoring changes based on evidence.

This is how the system should become commercially smarter over time.

---

## 34. WHAT WE ARE NOT BUILDING IN V1

Non-goals:
- public SaaS
- multi-user permissions
- billing
- polished dashboard
- mobile app
- large CRM
- Vapi-heavy architecture
- LinkedIn spam bot
- fully autonomous sales closer
- thousands of emails/day
- complex custom ML
- paid enrichment stack
- unnecessary cloud infrastructure

Primary user is one person.

Primary goal:
> Get the first real paying customers.

---

## 35. IMMEDIATE BUILD MILESTONE

The first meaningful product milestone is:

> **Enter any niche + geography + available services and receive a structured, evidence-backed Niche Knowledge Pack that tells the rest of the system what businesses to find, how to judge them, which ones to reject, and what problems/offers matter.**

Do not build discovery, outreach, Vapi, dashboards, or other attractive distractions before this milestone is proven.

---

## 36. CURRENT STATE AT HANDOFF

Agreed:
- strategy
- zero-new-cost constraint
- reusable niche brain concept
- prospect segmentation
- large-pool filtering strategy
- healthy + struggling-viable targeting
- explainable scoring
- fact/inference separation
- modular architecture
- n8n role
- ChatGPT role
- Codex role
- Ollama deferred
- Phase 1 first

Already available:
- n8n running via Docker
- ChatGPT
- Codex

Next work should be **building**, not restarting the strategy discussion.

---

## 37. FIRST ACTION IN THE NEW BUILD CHAT

Use the accompanying PRD and ask ChatGPT/Codex to begin **Phase 0 + the minimum scaffolding required for Phase 1**.

The first implementation output should establish:
1. repository structure
2. PRD/docs
3. config conventions
4. schemas for evidence + niche pack
5. SQLite schema/migrations
6. test strategy
7. minimal service boundary between n8n and Python
8. initial Niche Intelligence Engine contract

Then implement the smallest end-to-end Phase 1 slice.

---

# END OF CONTEXT
