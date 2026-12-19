# Quarterly Investment Research Memo Generator 

An autonomous multi-agent equity research pipeline that reviews an analyzes quarterly earnings results.  Enforces hedge-fund-level accounting discipline, audits management non-GAAP add-backs, detects executive evasiveness in earnings call transcripts, and pressure-tests investment theses against primary sources.

Built with **LangGraph**, **Pydantic v2**, and **NiceGUI**.

---

## Key Features

- **Multi-Agent Orchestration (LangGraph):** Employs a parallel fan-out / barrier fan-in architecture where financial normalization and transcript red-flag analysis execute concurrently before converging into a final thesis pressure-test synthesis memo.
- **Deterministic Financial Arithmetic:** Completely eliminates LLM mental math by using strict Python `Decimal` computations for the pre-tax EBIT bridge and True Free Cash Flow reconciliations.
- **Institutional Accounting Rules:** Automatically normalizes aggressive accounting:
  - Treats **Stock-Based Compensation (SBC)** as a real economic expense (never added back).
  - Enforces recurrence thresholds on restructuring/one-time charges ($< 2$ out of past 8 quarters).
  - Normalizes capitalized software/R&D additions under **ASC 350-40** into cash operating expenses and out of CapEx.
  - Monitors working capital distortions (DSO expansion, Accounts Receivable vs. revenue divergence).
- **Earnings Call Qualitative Auditing:** Contrasts prepared executive remarks against unscripted analyst Q&A to identify hedging language, guidance caveats, and dodged/unanswered questions backed by verbatim quotes and speaker attributions.
- **Adversarial Thesis Pressure-Testing:** Evaluates investment thesis pillars against primary filings and transcript evidence, grading each pillar (`INTACT`, `AT-RISK`, or `BROKEN`). Automatically falls back to a **Quarterly Takeaway Mode** when no thesis is supplied.
- **Dual Operating Modes & Modern Web UI:**
  - **Sample Company (Demo):** Instant, offline evaluation using bundled fixtures (`ACME`, `WIDG`).
  - **Live SEC EDGAR Ticker:** Automated retrieval of 10-Q/10-K filings, concurrent Item 2.02 8-K earnings releases, and footnote packets for live public equities, paired with **automated earnings call transcript importing via Alpha Vantage (`EARNINGS_CALL_TRANSCRIPT`) by default** when no transcript is uploaded.
  - Interactive **NiceGUI** web interface with real-time pipeline progress, filing/transcript provenance headers, live **Console** output tab, and local auto-reload on code changes.

---

## Tech Stack

- **Framework & Orchestration:** [LangGraph](https://github.com/langchain-ai/langgraph), [LangChain Core](https://github.com/langchain-ai/langchain)
- **Data Validation & Schemas:** [Pydantic v2](https://docs.pydantic.dev/) (`extra="forbid"`)
- **LLM Integration:** OpenAI / OpenRouter API (*configurable `DEFAULT_MODEL`, automatic `FALLBACK_MODEL`, per-stage reasoning effort, and `max_tokens` retry*)
- **Financial Ingestion:** `edgartools` (SEC EDGAR), `pypdf`, `python-pptx`
- **Transcript Ingestion:** Alpha Vantage `EARNINGS_CALL_TRANSCRIPT` API (`AlphaVantageTranscriptProvider`, default in Web UI), local `transcripts/` files (`LocalTranscriptProvider`), and Web UI `.md`/`.txt` uploads
- **Frontend / UI:** [NiceGUI](https://nicegui.io/)
- **Tooling & Environment:** Python 3.12+, `uv`, `pytest`, `ruff`

---

## LangGraph Architecture

The pipeline in [`src/research_agent/graph.py`](src/research_agent/graph.py) compiles a 4-node `StateGraph(ResearchState)` with parallel fan-out from `START` and a barrier fan-in before `END`:


```mermaid
flowchart LR
    START(["START"]) --> FIN["financial_analysis_node\n(LLM: SEC Filings & non-GAAP skill -> NormalizedFinancials)"]
    START --> TR["transcript_analysis_node\n(LLM: Earnings Call & red-flags skill -> TranscriptAnalysis,\nor skips if no transcript)"]
    FIN --> COMP["compute_financials_node\n(Deterministic Python Decimal: EBIT/FCF math, house rules & overrides)"]
    COMP --> SYN["thesis_synthesis_node\n(Barrier Fan-In LLM: Thesis Pressure-Test / Quarterly Takeaways -> InvestmentMemo)"]
    TR --> SYN
    SYN --> END_NODE(["END"])
```

---

## Project Structure

```text
investment-research-agent/
├── pyproject.toml              # Dependencies & build configuration (uv)
├── render.yaml                 # Cloud deployment specification
├── skills/                     # Institutional methodology rulebooks
│   ├── non-gaap-adjustments/   # Accounting discipline & ASC 350-40 normalization
│   ├── earnings-red-flags/     # Transcript evasion & hedging detection
│   └── thesis-pressure-test/   # Pillar decomposition & falsification rubric
├── fixtures/                   # Deterministic offline demo companies
│   ├── acme_corp/              # Synthetic 10-Q excerpt, transcript, and thesis
│   └── widget_co/              # Synthetic 10-Q excerpt, transcript, and thesis
├── transcripts/                # Transcripts archive (e.g., PANW)
├── src/research_agent/
│   ├── graph.py                # LangGraph DAG topology (fan-out / barrier fan-in)
│   ├── schemas.py              # Strict Pydantic contracts & ResearchState
│   ├── compute_financials.py   # Deterministic Decimal EBIT/FCF compute engine
│   ├── edgar_loader.py         # SEC EDGAR live packet builder & footnote extractor
│   ├── transcript_loader.py    # Modular Alpha Vantage, local file & pluggable transcript providers
│   ├── skill_loader.py         # YAML frontmatter + Markdown parser for skills
│   ├── tools.py                # Fixture loaders & document extraction helpers
│   └── web_app.py              # NiceGUI web interface
└── tests/                      # Pytest suite covering DAG, math, loaders & UI
```

---

## Quickstart

### 1. Installation

Clone the repository and install dependencies using [`uv`](https://github.com/astral-sh/uv):

```bash
git clone https://github.com/your-username/investment-research-agent.git
cd investment-research-agent
uv sync
```

### 2. Environment Configuration

Create a `.env` file in the project root:

```ini
# LLM Provider API Key (OpenRouter or OpenAI)
OPENROUTER_API_KEY=your_openrouter_api_key
# Or:
# OPENAI_API_KEY=your_openai_api_key

# Required for live SEC EDGAR filing ingestion (User-Agent header format):
SEC_EDGAR_IDENTITY="YourName yourname@example.com"

# Automated earnings call transcript retrieval (default provider in the Web UI):
ALPHAVANTAGE_API_KEY=your_alpha_vantage_api_key
# Optional: "alpha_vantage" (used automatically by web_app.py) or "local" (default for headless CLI):
TRANSCRIPT_PROVIDER=alpha_vantage

# Optional: Model, fallback, token budget & per-stage reasoning effort overrides
DEFAULT_MODEL=google/gemini-4-hydrogen
FALLBACK_MODEL=google/gemini-2.5-flash
LLM_MAX_TOKENS=16000
LLM_FINANCIAL_REASONING_EFFORT=low
LLM_TRANSCRIPT_REASONING_EFFORT=low
LLM_SYNTHESIS_REASONING_EFFORT=medium
```

### Automated Earnings Call Transcript Ingestion

When running a **Live SEC EDGAR Ticker** analysis, [`transcript_loader.py`](src/research_agent/transcript_loader.py) resolves earnings call transcripts automatically in the following order:

1. **Uploaded / Explicit Transcript:** Uses a `.md` or `.txt` transcript uploaded in the Web UI (or `transcript_text` / `transcript_path` passed to `run_research()`).
2. **Sample Fixtures:** Uses bundled transcripts for demo tickers (`ACME`, `WIDG`).
3. **Local `transcripts/` Directory (`LocalTranscriptProvider`):** Checks `transcripts/{TICKER}_{PERIOD}.*` and `transcripts/{TICKER}.*` (`.md`, `.txt`, `.pdf`).
4. **Alpha Vantage API (`AlphaVantageTranscriptProvider`, Web UI Default):** If no transcript is uploaded or found locally, the Web UI defaults `TRANSCRIPT_PROVIDER` to `alpha_vantage` and queries Alpha Vantage's `EARNINGS_CALL_TRANSCRIPT` endpoint (probing up to the 4 most recent quarters). It captures `speaker`, `title`, and `content` turns while discarding Alpha Vantage `sentiment` scores, and records the source, fiscal quarter, and call date in `TranscriptAuditRecord` and the Investment Memo header.
5. **Graceful Skip:** If `ALPHAVANTAGE_API_KEY` is unset or no transcript is available, transcript analysis is skipped cleanly and the memo is synthesized from SEC filings alone.

### 3. Run the Web Application

Launch the local interactive NiceGUI dashboard:

```bash
uv run python -m research_agent.web_app
```

Then open `http://localhost:8080` in your web browser.

### 4. Run CLI Headless Research

Execute an end-to-end analysis directly via Python:

```python
from research_agent.graph import run_research

# Run sample company demo
state = run_research(ticker="ACME")
print(state["final_memo"].model_dump_json(indent=2))
```

### 5. Run Verification & Tests

Run test suites and linting checks:

```bash
# Run all unit and integration tests
uv run pytest -v

# Run linter checks
uv run ruff check .
```

---
## Roadmap

- [x] **Phase 1 — Foundation:** `uv` environment, strict Pydantic v2 data contracts, modular `SKILL.md` rulebooks, deterministic tools, `ACME` test fixtures, and unit tests.
- [x] **Phase 2 — Multi-Agent LangGraph Pipeline:** Parallel fan-out across the Financial Normalization Agent and Transcript Red-Flag Agent, converging into the Thesis Pressure-Test Synthesis Agent.
- [x] **Phase 3 — Web UI and Deployment:** — Lightweight web interface and interactive memo inspection.  Deploy on Render (or similar)
- [x] **Phase 4 — Live Filings & Transcripts:** SEC EDGAR / real transcript ingestion
- [ ]  **Phase 5 — Accuracy Testing & Further Adjustment Handling:** Check accuracy of financial analysis and add handing of additional adjustments beyond basic SBC, Software Capitalization, etc

