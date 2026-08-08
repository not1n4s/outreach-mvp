# AGENTS.md

Permanent engineering rules for this repository:

1. Read docs/PRD_v0.1.txt before architectural changes.
2. Read docs/FULL_CONTEXT.md when the reasoning behind a requirement matters.
3. Do not introduce paid software, APIs, or infrastructure without explicit approval.
4. Prefer local/open-source components.
5. Keep external providers replaceable where practical.
6. Business logic belongs in version-controlled Python code, not giant n8n Code nodes.
7. AI outputs must eventually use explicit structured schemas.
8. Never invent evidence or company facts.
9. Preserve FACT versus INFERENCE.
10. Important decisions and scores must remain explainable.
11. External calls must eventually have timeout/error/retry/logging handling.
12. Never commit credentials or secrets.
13. Add tests for new behavior.
14. Do not build UI unless explicitly requested.
15. Do not modify unrelated modules.
16. Keep components modular.
17. Do not introduce Ollama unless a later task explicitly approves it.
18. Do not proceed into later OUTREACH MVP phases merely because they are easy to scaffold.
