# Institutional Investment Research Agent

A multi-agent fundamental equity research pipeline built with **LangGraph**, **Pydantic v2**, and modular **`SKILL.md`** methodology files. Designed to enforce institutional accounting rigor, surface management hedging in earnings calls, and pressure-test investment theses against disconfirming primary-source evidence.

---

## Core Design Principles

1. **Decoupled Institutional Methodology (`skills/*/SKILL.md`):** Agents defined with "house" rules, such as treating Stock-Based Comp as a real economic expense, adding back frequent to "non-recurring" expenses, un-capitalizing certain types of software and other R&D, and grading thesis pillars.  Skills live in version-controlled Markdown + YAML frontmatter files rather than hardcoded prompt strings.
2. **Strict Schema Enforcement (`Pydantic v2`):** All intermediate and final agent outputs (`NormalizedFinancials`, `TranscriptAnalysis`, `InvestmentMemo`) use strict `extra="forbid"` Pydantic models to prevent free-text drift across parallel LangGraph branches.
3. **Deterministic Financial Arithmetic (`tools.py`):** Filing retrieval and EBIT/FCF bridge math run through deterministic `@tool` functions (`Decimal` arithmetic) so LLMs never perform mental math.

---

## Project Structure

```text
investment-research-agent/
├── src/research_agent/
│   ├── __init__.py
│   ├── schemas.py        # Strict Pydantic v2 contracts & LangGraph ResearchState
│   ├── skill_loader.py   # YAML frontmatter + Markdown parser for SKILL.md modules
│   └── tools.py          # Deterministic fixture loaders & EBIT bridge verification
├── skills/
│   ├── non-gaap-adjustments/SKILL.md
│   ├── earnings-red-flags/SKILL.md
│   └── thesis-pressure-test/SKILL.md
├── fixtures/
│   └── acme_corp/        # Synthetic Q3 10-Q, earnings transcript, and 3-pillar bull thesis
└── tests/
    └── test_foundation.py
```

## Roadmap

- [x] **Phase 1 — Foundation:** `uv` environment, strict Pydantic v2 data contracts, modular `SKILL.md` rulebooks, deterministic tools, `ACME` test fixtures, and unit tests.
- [ ] **Phase 2 — Multi-Agent LangGraph Pipeline:** Parallel fan-out across the Financial Normalization Agent and Transcript Red-Flag Agent, converging into the Thesis Pressure-Test Synthesis Agent.
- [ ] **Phase 3 — Web UI and Deployment:** — Lightweight web interface and interactive memo inspection.  Deploy on Render (or similar)
- [ ] **Phase 4 — Live Filings:** SEC EDGAR / real transcript ingestion

