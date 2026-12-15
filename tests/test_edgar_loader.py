"""Unit tests for live SEC EDGAR ingestion, footnote registry, and graph fallback."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from research_agent import edgar_loader, graph
from research_agent.compute_financials import compute_financials_node
from research_agent.edgar_loader import (
    DEFAULT_FOOTNOTE_TOPICS,
    PendingPeriodicFilingError,
    configure_edgar_identity,
    extract_targeted_footnotes,
    load_live_edgar_packet,
)
from research_agent.graph import build_research_graph, run_research
from research_agent.schemas import (
    AdjustmentLineItem,
    FilingAuditRecord,
    InvestmentMemo,
    NormalizedFinancials,
)


@dataclass
class _FakeNote:
    title: str
    body: str

    def to_markdown(self) -> str:
        return self.body


class _FakeStatement:
    def __init__(self, markdown: str) -> None:
        self._markdown = markdown

    def to_markdown(self) -> str:
        return self._markdown


class _FakeFinancials:
    def __init__(self, fiscal_period: str = "Q3", cf_period_label: str = "Nine Months Ended") -> None:
        self.xb = SimpleNamespace(entity_info={"fiscal_period": fiscal_period})
        self._cf_label = cf_period_label

    def income_statement(self) -> _FakeStatement:
        return _FakeStatement("| Revenue (Three Months Ended) | $500.0M |")

    def balance_sheet(self) -> _FakeStatement:
        return _FakeStatement("| Accounts Receivable | $120.0M |")

    def cash_flow_statement(self) -> _FakeStatement:
        return _FakeStatement(f"| Operating Cash Flow ({self._cf_label}) | $210.0M |")


class _FakeTenQ:
    def __init__(self, *, fiscal_period: str = "Q3", cf_label: str = "Nine Months Ended") -> None:
        self.company = "Example Tech Corp."
        self.period_of_report = "2026-09-30"
        self.filing_date = "2026-10-30"
        self.financials = _FakeFinancials(fiscal_period=fiscal_period, cf_period_label=cf_label)
        self.notes = [
            _FakeNote("Note 3 — Revenue and Remaining Performance Obligations", "RPO was $1.2B."),
            _FakeNote("Note 5 — Capitalized Software & Intangibles", "Capitalized $14M under ASC 350."),
            _FakeNote("Note 7 — Stock-Based Compensation", "SBC expense was $45M (9M YTD)."),
            _FakeNote("Note 8 — Restructuring and Severance", "Recorded $6M severance charges."),
            _FakeNote("Note 10 — Long-Term Debt and Credit Facilities", "Senior notes due 2030."),
            _FakeNote("Note 11 — Operating Leases", "Right-of-use lease assets were $40M."),
            _FakeNote("Note 12 — Defined Benefit Pension Plans", "Pension obligations were $12M."),
        ]

    def get_item_with_part(self, part: str, item: str) -> str:
        if part == "Part I" and item == "Item 2":
            return "Liquidity and Capital Resources: Cash and marketable securities totaled $300M."
        return ""


class _FakeTenQFiling:
    def __init__(
        self,
        obj: Any,
        *,
        form: str = "10-Q",
        filing_date: str = "2026-10-30",
        period_of_report: str = "2026-09-30",
        accession_number: str = "0000789019-26-000123",
        homepage_url: str = "https://www.sec.gov/Archives/edgar/data/789019/000078901926000123-index.htm",
    ) -> None:
        self._obj = obj
        self.form = form
        self.filing_date = filing_date
        self.period_of_report = period_of_report
        self.accession_number = accession_number
        self.homepage_url = homepage_url

    def obj(self) -> Any:
        return self._obj

    def text(self) -> str:
        return "Raw 10-Q fallback text"


class _FakePressRelease:
    def __init__(self, text: str) -> None:
        self._text = text

    def to_markdown(self) -> str:
        return self._text


class _FakeEightKFiling:
    def __init__(
        self,
        filing_date: str,
        items: list[str],
        release_text: str,
        *,
        accession_number: str = "0000789019-26-000120",
        period_of_report: str = "2026-10-29",
        filing_url: str = "https://www.sec.gov/Archives/edgar/data/789019/000078901926000120-index.htm",
    ) -> None:
        self.form = "8-K"
        self.filing_date = filing_date
        self.period_of_report = period_of_report
        self.items = items
        self.accession_number = accession_number
        self.filing_url = filing_url
        self._release_text = release_text

    def obj(self) -> Any:
        return SimpleNamespace(press_releases=[_FakePressRelease(self._release_text)])


class _FakeFilingsCollection:
    def __init__(self, filings: list[Any]) -> None:
        self._filings = filings

    def latest(self) -> Any:
        return self._filings[0] if self._filings else None

    def head(self, count: int) -> list[Any]:
        return self._filings[:count]


class _FakeEdgarModule:
    def __init__(
        self,
        tenq_filing: Any,
        eightk_filings: list[Any],
        *,
        tenk_filing: Any = None,
    ) -> None:
        self.identities: list[str] = []
        self._tenq_filing = tenq_filing
        self._tenk_filing = tenk_filing
        self._eightk_filings = eightk_filings

    def set_identity(self, identity: str) -> None:
        self.identities.append(identity)

    def Company(self, ticker: str) -> Any:
        tenq_filing = self._tenq_filing
        tenk_filing = self._tenk_filing
        eightk_filings = self._eightk_filings

        class _FakeCompany:
            name = f"{ticker} Inc."

            def get_filings(self, *, form: str) -> _FakeFilingsCollection:
                if form == "10-Q":
                    return _FakeFilingsCollection([tenq_filing] if tenq_filing else [])
                if form == "10-K":
                    return _FakeFilingsCollection([tenk_filing] if tenk_filing else [])
                if form == "8-K":
                    return _FakeFilingsCollection(eightk_filings)
                return _FakeFilingsCollection([])

        return _FakeCompany()


def test_configure_edgar_identity_requires_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(edgar_loader, "load_dotenv", lambda: None)
    monkeypatch.delenv("SEC_EDGAR_IDENTITY", raising=False)
    with pytest.raises(ValueError, match="SEC_EDGAR_IDENTITY"):
        configure_edgar_identity()

    fake_edgar = _FakeEdgarModule(tenq_filing=None, eightk_filings=[])
    monkeypatch.setenv("SEC_EDGAR_IDENTITY", "Analyst Name analyst@example.com")
    monkeypatch.setattr(edgar_loader, "_import_edgar", lambda: fake_edgar)
    assert configure_edgar_identity() == "Analyst Name analyst@example.com"
    assert fake_edgar.identities == ["Analyst Name analyst@example.com"]


def test_extract_targeted_footnotes_filters_and_supports_custom_topics() -> None:
    tenq = _FakeTenQ()

    default_notes = extract_targeted_footnotes(tenq)
    assert set(default_notes.keys()) == set(DEFAULT_FOOTNOTE_TOPICS)
    assert "### Footnote [sbc]: Note 7 — Stock-Based Compensation" in default_notes["sbc"]
    assert "### Footnote [restructuring]: Note 8 — Restructuring" in default_notes["restructuring"]
    assert "Capitalized $14M" in default_notes["intangibles_software"]
    assert "RPO was $1.2B." in default_notes["revenue_working_capital"]

    combined_default = "\n".join(default_notes.values())
    assert "Long-Term Debt" not in combined_default
    assert "Operating Leases" not in combined_default
    assert "Pension Plans" not in combined_default

    # Extending with registered topic ("debt") + ad-hoc custom topic ("pensions")
    extended_notes = extract_targeted_footnotes(
        tenq,
        topics=[*DEFAULT_FOOTNOTE_TOPICS, "debt"],
        extra_keywords={"pensions": ["defined benefit", "pension"]},
    )
    assert "debt" in extended_notes
    assert "Senior notes due 2030." in extended_notes["debt"]
    assert "pensions" in extended_notes
    assert "Pension obligations were $12M." in extended_notes["pensions"]


def test_load_live_edgar_packet_attaches_concurrent_8k_and_ytd_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_tenq_filing = _FakeTenQFiling(_FakeTenQ(fiscal_period="Q3", cf_label="Nine Months Ended"))
    fake_8k = _FakeEightKFiling(
        filing_date="2026-10-29",
        items=["2.02", "9.01"],
        release_text="Adjusted EBITDA was $140M; Non-GAAP FCF was $95M.",
        accession_number="0000789019-26-000120",
    )
    unrelated_8k = _FakeEightKFiling(
        filing_date="2026-10-25",
        items=["5.02"],
        release_text="Director appointment.",
        accession_number="0000789019-26-000110",
    )
    stale_202_8k = _FakeEightKFiling(
        filing_date="2026-07-28",
        items=["2.02", "9.01"],
        release_text="Prior quarter earnings release.",
        accession_number="0000789019-26-000080",
    )
    fake_edgar = _FakeEdgarModule(fake_tenq_filing, [unrelated_8k, stale_202_8k, fake_8k])

    monkeypatch.setenv("SEC_EDGAR_IDENTITY", "Test Analyst test@example.com")
    monkeypatch.setattr(edgar_loader, "_import_edgar", lambda: fake_edgar)

    packet = load_live_edgar_packet("MSFT", footnote_topics=[*DEFAULT_FOOTNOTE_TOPICS, "debt"])
    text = packet["filing_text"]
    source_filings = packet["source_filings"]

    assert packet["cash_flow_period_basis"] == "9M_YTD"
    assert "## SEC Filing Provenance" in text
    assert "0000789019-26-000123" in text
    assert "0000789019-26-000120" in text
    assert "9M YTD Cash Flow Statement" in text
    assert "9M_YTD" in text
    assert "Liquidity and Capital Resources" in text
    assert "Adjusted EBITDA was $140M" in text
    assert "Director appointment." not in text
    assert "Prior quarter earnings release." not in text
    assert "### Footnote [debt]:" in text

    # Provenance must include only the consumed 10-Q and concurrent 2.02 8-K
    assert len(source_filings) == 2
    assert source_filings[0].form == "10-Q"
    assert source_filings[0].filing_date == "2026-10-30"
    assert source_filings[0].period_of_report == "2026-09-30"
    assert source_filings[0].accession_number == "0000789019-26-000123"

    assert source_filings[1].form == "8-K"
    assert source_filings[1].filing_date == "2026-10-29"
    assert source_filings[1].period_of_report == "2026-10-29"
    assert source_filings[1].accession_number == "0000789019-26-000120"
    assert source_filings[1].items == ["2.02", "9.01"]

    recorded_accessions = {rec.accession_number for rec in source_filings}
    assert "0000789019-26-000110" not in recorded_accessions
    assert "0000789019-26-000080" not in recorded_accessions

    # Q1 standalone 3M labeling check
    q1_filing = _FakeTenQFiling(_FakeTenQ(fiscal_period="Q1", cf_label="Three Months Ended"))
    fake_edgar_q1 = _FakeEdgarModule(q1_filing, [])
    monkeypatch.setattr(edgar_loader, "_import_edgar", lambda: fake_edgar_q1)
    q1_packet = load_live_edgar_packet("MSFT")
    assert q1_packet["cash_flow_period_basis"] == "3M"
    assert "3-Month Standalone Income Statement & 3-Month Cash Flow Statement" in q1_packet["filing_text"]


def test_unknown_ticker_falls_back_to_live_edgar_and_skips_missing_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_edgar_calls: list[dict[str, Any]] = []

    expected_records = [
        FilingAuditRecord(
            form="10-Q",
            filing_date="2026-10-30",
            period_of_report="2026-09-30",
            accession_number="0001111111-26-000010",
            description="Primary quarterly report",
        ),
        FilingAuditRecord(
            form="8-K",
            filing_date="2026-10-29",
            period_of_report="2026-10-29",
            accession_number="0001111111-26-000009",
            items=["2.02", "9.01"],
            description="Concurrent earnings release (Exhibit 99.1)",
        ),
    ]

    def _fake_load_live_edgar_packet(
        ticker: str,
        *,
        footnote_topics: Any = None,
        extra_footnote_keywords: Any = None,
    ) -> dict[str, Any]:
        captured_edgar_calls.append(
            {
                "ticker": ticker,
                "footnote_topics": footnote_topics,
                "extra_footnote_keywords": extra_footnote_keywords,
            }
        )
        return {
            "filing_text": f"Live EDGAR packet for {ticker} (9M_YTD cash flows)",
            "source_filings": expected_records,
        }

    monkeypatch.setattr(graph, "load_live_edgar_packet", _fake_load_live_edgar_packet)

    live_financials = NormalizedFinancials(
        ticker="LIVECO",
        period="Q3 2026",
        gaap_operating_income=40.0,
        house_adjusted_ebit=40.0,
        house_free_cash_flow=120.0,
        adjustments=[
            AdjustmentLineItem(
                item_name="Stock-Based Compensation",
                amount_millions=45.0,
                treatment="DEDUCTED_AS_REAL_COST",
                rationale="Real recurring expense.",
                filing_citation="10-Q Note 7",
            )
        ],
        accounting_red_flags=[],
        extra_metrics={
            "revenue_millions": 500.0,
            "cash_flow_period_basis": "9M_YTD",
        },
    )
    live_memo = InvestmentMemo(
        ticker="LIVECO",
        executive_summary="Quarterly earnings-quality memo completed cleanly without transcript.",
        overall_thesis_status="UNSPECIFIED",
        pillar_verdicts=[],
        key_financial_takeaways=[
            "House EBIT equals GAAP EBIT ($40.0M) after excluding $45.0M SBC add-back (10-Q Note 7).",
            "House FCF is $120.0M reported on a 9M_YTD cash flow basis (10-Q Statement of Cash Flows).",
        ],
        recommended_follow_up_questions=["Confirm standalone Q3 FCF conversion."],
    )

    class _LiveMockLLM:
        def __init__(self) -> None:
            self.financial_inputs: list[str] = []
            self.memo_inputs: list[str] = []
            self.transcript_called = False

        def with_structured_output(self, schema: type[BaseModel], **_kwargs: Any) -> Any:
            parent = self

            class _Runner:
                def invoke(self, messages: list[Any]) -> BaseModel:
                    joined = "\n".join(str(m.content) for m in messages)
                    if schema is NormalizedFinancials:
                        parent.financial_inputs.append(joined)
                        return live_financials
                    if schema is InvestmentMemo:
                        parent.memo_inputs.append(joined)
                        return live_memo
                    parent.transcript_called = True
                    raise AssertionError("transcript_analysis_node should skip when no transcript")

            return _Runner()

    mock_llm = _LiveMockLLM()
    state = run_research(
        "LIVECO",
        footnote_topics=[*DEFAULT_FOOTNOTE_TOPICS, "debt"],
        llm=mock_llm,
    )

    assert len(captured_edgar_calls) == 1
    assert captured_edgar_calls[0]["ticker"] == "LIVECO"
    assert "debt" in captured_edgar_calls[0]["footnote_topics"]
    assert not mock_llm.transcript_called
    assert state["errors"] == []
    assert state["transcript_analysis"] is None
    assert state["financials"] is not None
    assert state["financials"].extra_metrics["cash_flow_period_basis"] == "9M_YTD"
    assert state["final_memo"] is not None
    assert state["final_memo"].overall_thesis_status == "UNSPECIFIED"
    assert state["final_memo"].pillar_verdicts == []
    assert state["source_filings"] == expected_records
    assert state["final_memo"].source_filings == expected_records
    assert any("0001111111-26-000010" in entry for entry in state["audit_trail"])
    assert any("0001111111-26-000009" in entry for entry in state["audit_trail"])
    assert "0001111111-26-000010" in mock_llm.memo_inputs[0]
    assert "Live EDGAR packet for LIVECO" in mock_llm.financial_inputs[0]
    assert "Filing provenance: source=sec_edgar;" in mock_llm.financial_inputs[0]
    assert (
        "form=10-Q, period=2026-09-30, filed=2026-10-30, accession=0001111111-26-000010"
        in mock_llm.financial_inputs[0]
    )
    assert (
        "form=8-K, period=2026-10-29, filed=2026-10-29, accession=0001111111-26-000009"
        in mock_llm.financial_inputs[0]
    )
    assert "QUARTERLY TAKEAWAY MODE" in mock_llm.memo_inputs[0]
    assert "NOT PROVIDED" in mock_llm.memo_inputs[0]


def test_compute_node_preserves_cash_flow_period_basis_string() -> None:
    fin = NormalizedFinancials(
        ticker="LIVECO",
        period="Q3 2026",
        gaap_operating_income=40.0,
        house_adjusted_ebit=40.0,
        house_free_cash_flow=120.0,
        adjustments=[],
        accounting_red_flags=[],
        extra_metrics={"cash_flow_period_basis": "9M_YTD", "revenue_millions": 500.0},
    )
    out = compute_financials_node({"ticker": "LIVECO", "thesis_text": "", "financials": fin, "transcript_analysis": None, "final_memo": None, "errors": []})
    assert out["financials"].extra_metrics["cash_flow_period_basis"] == "9M_YTD"


def test_pending_10q_after_recent_8k_aborts_before_parsing_or_llm(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When a newer 8-K lacks a filed 10-Q/10-K, abort immediately with zero parsing/LLM calls."""

    class _NoParseTenQFiling(_FakeTenQFiling):
        def obj(self) -> Any:
            raise AssertionError("10-Q .obj() should not be parsed when a newer 8-K lacks 10-Q/K")

    class _NoParseEightKFiling(_FakeEightKFiling):
        def obj(self) -> Any:
            raise AssertionError("8-K .obj() should not be parsed when aborting on pending 10-Q/K")

    q3_tenq = _NoParseTenQFiling(
        _FakeTenQ(fiscal_period="Q3", cf_label="Nine Months Ended"),
        filing_date="2026-10-30",
        period_of_report="2026-09-30",
        accession_number="0000789019-26-000123",
    )
    q3_matching_8k = _NoParseEightKFiling(
        filing_date="2026-10-29",
        items=["2.02", "9.01"],
        release_text="Q3 earnings release matching the Q3 10-Q.",
        accession_number="0000789019-26-000120",
    )
    newer_q4_unfiled_8k = _NoParseEightKFiling(
        filing_date="2026-12-10",
        items=["2.02", "9.01"],
        release_text="Q4 preliminary earnings release before Q4 10-K was filed.",
        accession_number="0000789019-26-000200",
        period_of_report="2026-12-10",
    )

    fake_edgar = _FakeEdgarModule(
        q3_tenq,
        [newer_q4_unfiled_8k, q3_matching_8k],
    )
    monkeypatch.setenv("SEC_EDGAR_IDENTITY", "Test Analyst test@example.com")
    monkeypatch.setattr(edgar_loader, "_import_edgar", lambda: fake_edgar)
    caplog.set_level("WARNING", logger="research_agent.edgar_loader")

    with pytest.raises(PendingPeriodicFilingError) as exc_info:
        load_live_edgar_packet("NVDA")

    msg = str(exc_info.value)
    assert "2026-12-10" in msg
    assert "0000789019-26-000200" in msg
    assert "try again once the corresponding 10-Q or 10-K has been filed" in msg
    assert "try again once the corresponding 10-Q or 10-K has been filed" in caplog.text


def test_selects_10k_for_fiscal_q4_when_newer_or_no_10q(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use Form 10-K for fiscal Q4 when newer than Q3 10-Q or when 10-Q is absent."""

    class _FakeTenK(_FakeTenQ):
        def __init__(self) -> None:
            super().__init__(fiscal_period="FY", cf_label="Twelve Months Ended")
            self.period_of_report = "2026-12-31"
            self.filing_date = "2027-02-15"

        def get_item_with_part(self, part: str, item: str) -> str:
            if part == "Part II" and item == "Item 7":
                return "FY 2026 MD&A Liquidity: Cash flows and full-year Non-GAAP table."
            return ""

    q3_tenq = _FakeTenQFiling(
        _FakeTenQ(fiscal_period="Q3", cf_label="Nine Months Ended"),
        form="10-Q",
        filing_date="2026-10-30",
        period_of_report="2026-09-30",
        accession_number="0000789019-26-000123",
    )
    q4_tenk = _FakeTenQFiling(
        _FakeTenK(),
        form="10-K",
        filing_date="2027-02-15",
        period_of_report="2026-12-31",
        accession_number="0000789019-27-000010",
    )
    q3_8k = _FakeEightKFiling(
        filing_date="2026-10-29",
        items=["2.02"],
        release_text="Q3 2026 earnings release.",
        accession_number="0000789019-26-000120",
    )
    q4_8k = _FakeEightKFiling(
        filing_date="2027-02-10",
        items=["2.02", "9.01"],
        release_text="Q4 and Full-Year 2026 earnings release.",
        accession_number="0000789019-27-000008",
        period_of_report="2027-02-10",
    )

    monkeypatch.setenv("SEC_EDGAR_IDENTITY", "Test Analyst test@example.com")

    # Case 1: Both Q3 10-Q and newer Q4 10-K exist -> picks 10-K + Q4 8-K
    fake_edgar = _FakeEdgarModule(q3_tenq, [q4_8k, q3_8k], tenk_filing=q4_tenk)
    monkeypatch.setattr(edgar_loader, "_import_edgar", lambda: fake_edgar)

    packet = load_live_edgar_packet("AAPL")
    assert packet["cash_flow_period_basis"] == "12M_YTD"
    assert packet["period_of_report"] == "2026-12-31"
    assert packet["warnings"] == []
    assert "## Part II, Item 7 — Management's Discussion & Analysis (MD&A)" in packet["filing_text"]
    assert "FY 2026 MD&A Liquidity" in packet["filing_text"]
    assert "Q4 and Full-Year 2026 earnings release." in packet["filing_text"]
    assert "Q3 2026 earnings release." not in packet["filing_text"]
    assert [rec.form for rec in packet["source_filings"]] == ["10-K", "8-K"]
    assert [rec.accession_number for rec in packet["source_filings"]] == [
        "0000789019-27-000010",
        "0000789019-27-000008",
    ]

    # Case 2: No 10-Q filings at all -> picks 10-K cleanly instead of FileNotFoundError
    fake_edgar_no_10q = _FakeEdgarModule(None, [q4_8k], tenk_filing=q4_tenk)
    monkeypatch.setattr(edgar_loader, "_import_edgar", lambda: fake_edgar_no_10q)
    packet_only_10k = load_live_edgar_packet("AAPL")
    assert packet_only_10k["source_filings"][0].form == "10-K"


def test_pending_10q_terminates_run_with_zero_llm_or_transcript_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Terminates run_research and direct graph runs immediately with zero LLM/transcript calls."""
    from research_agent.web_app import extract_filing_warnings

    q3_tenq = _FakeTenQFiling(
        _FakeTenQ(fiscal_period="Q3", cf_label="Nine Months Ended"),
        filing_date="2026-10-30",
        period_of_report="2026-09-30",
        accession_number="0000789019-26-000123",
    )
    newer_q4_8k = _FakeEightKFiling(
        filing_date="2026-12-10",
        items=["2.02", "9.01"],
        release_text="Q4 release before 10-K.",
        accession_number="0000789019-26-000200",
        period_of_report="2026-12-10",
    )
    fake_edgar = _FakeEdgarModule(q3_tenq, [newer_q4_8k])
    monkeypatch.setenv("SEC_EDGAR_IDENTITY", "Test Analyst test@example.com")
    monkeypatch.setattr(edgar_loader, "_import_edgar", lambda: fake_edgar)
    monkeypatch.setattr(graph, "load_live_edgar_packet", load_live_edgar_packet)

    def _fail_if_transcript_called(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Transcript loader should not run when 10-Q/10-K is pending")

    monkeypatch.setattr(graph, "load_transcript_with_metadata", _fail_if_transcript_called)

    llm_calls: list[type[BaseModel]] = []

    class _ZeroUsageLLM:
        def with_structured_output(self, schema: type[BaseModel], **_kwargs: Any) -> Any:
            class _Runner:
                def invoke(self, _messages: list[Any]) -> BaseModel:
                    llm_calls.append(schema)
                    raise AssertionError(f"LLM should not be called ({schema.__name__})")

            return _Runner()

    progress_events: list[tuple[int, str]] = []
    state = run_research(
        "NVDA",
        llm=_ZeroUsageLLM(),
        on_progress=lambda pct, msg: progress_events.append((pct, msg)),
    )

    assert llm_calls == []
    assert state["financials"] is None
    assert state["transcript_analysis"] is None
    assert state["final_memo"] is None
    assert state["errors"] == []
    assert state.get("halted_reason")
    assert "try again once the corresponding 10-Q or 10-K has been filed" in state["halted_reason"]

    ui_warnings = extract_filing_warnings(state)
    assert len(ui_warnings) == 1
    assert "2026-12-10" in ui_warnings[0]
    assert progress_events[-1][0] == 100
    assert "waiting for 10-Q/10-K filing" in progress_events[-1][1]

    # Direct build_research_graph() runs also skip compute + synthesis LLM cleanly
    direct_state = build_research_graph(llm=_ZeroUsageLLM()).invoke(
        {
            "ticker": "NVDA",
            "thesis_text": "",
            "transcript_text": "",
            "financials": None,
            "transcript_analysis": None,
            "final_memo": None,
            "errors": [],
        }
    )
    assert llm_calls == []
    assert direct_state["final_memo"] is None
    assert direct_state["errors"] == []
    assert direct_state.get("halted_reason")


def test_only_earnings_release_8ks_with_item_202_are_retrieved_or_parsed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject non-2.02 8-Ks (e.g., 5.02, 7.01, 8.01, 9.01-only, 12.02) and look past >15 8-Ks."""
    assert edgar_loader._is_earnings_release_8k(SimpleNamespace(form="8-K", items=["2.02"])) is True
    assert (
        edgar_loader._is_earnings_release_8k(SimpleNamespace(form="8-K", items=["2.02", "9.01"]))
        is True
    )
    assert (
        edgar_loader._is_earnings_release_8k(
            SimpleNamespace(form="8-K/A", items=["Item 2.02", "Item 9.01"])
        )
        is True
    )
    assert edgar_loader._is_earnings_release_8k(SimpleNamespace(form="8-K", items="2.02, 9.01")) is True

    for non_earnings_items in (
        ["9.01"],
        ["5.02", "9.01"],
        ["7.01", "9.01"],
        ["8.01", "9.01"],
        ["12.02"],
        [],
    ):
        assert (
            edgar_loader._is_earnings_release_8k(
                SimpleNamespace(form="8-K", items=non_earnings_items)
            )
            is False
        )

    class _NoParseNonEarnings8K(_FakeEightKFiling):
        def obj(self) -> Any:
            raise AssertionError(
                f"Non-earnings 8-K (items={self.items}) must never be parsed"
            )

    assert (
        edgar_loader._extract_exhibit_99_1_text(
            _NoParseNonEarnings8K("2026-11-20", ["7.01", "9.01"], "Investor slides.")
        )
        == ""
    )

    tenq = _FakeTenQFiling(
        _FakeTenQ(fiscal_period="Q3", cf_label="Nine Months Ended"),
        filing_date="2026-10-30",
        period_of_report="2026-09-30",
        accession_number="0000789019-26-000123",
    )
    # 20 recent non-earnings 8-Ks (filed AFTER the 10-Q!) sit ahead of the Item 2.02 8-K
    unrelated_8ks = [
        _NoParseNonEarnings8K(
            filing_date="2026-12-05",
            items=["5.02", "9.01"] if idx % 3 == 0 else (["7.01", "9.01"] if idx % 3 == 1 else ["9.01"]),
            release_text=f"Non-earnings 8-K #{idx}",
            accession_number=f"0000789019-26-99{idx:04d}",
        )
        for idx in range(20)
    ]
    earnings_8k = _FakeEightKFiling(
        filing_date="2026-10-29",
        items=["2.02", "9.01"],
        release_text="Valid Q3 earnings press release.",
        accession_number="0000789019-26-000120",
    )

    fake_edgar = _FakeEdgarModule(tenq, [*unrelated_8ks, earnings_8k])
    monkeypatch.setenv("SEC_EDGAR_IDENTITY", "Test Analyst test@example.com")
    monkeypatch.setattr(edgar_loader, "_import_edgar", lambda: fake_edgar)

    packet = load_live_edgar_packet("AAPL")
    assert [rec.accession_number for rec in packet["source_filings"]] == [
        "0000789019-26-000123",
        "0000789019-26-000120",
    ]
    assert "Valid Q3 earnings press release." in packet["filing_text"]
    assert "Non-earnings 8-K" not in packet["filing_text"]
