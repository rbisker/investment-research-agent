"""Unit tests for streaming progress reporting in ``run_research``."""

from __future__ import annotations

import itertools
from typing import Any

import pytest
from pydantic import BaseModel

from research_agent import graph
from research_agent.graph import NODE_PROGRESS, run_research
from research_agent.schemas import (
    AdjustmentLineItem,
    FilingDiffAnalysis,
    FilingDiffSignal,
    InvestmentMemo,
    NormalizedFinancials,
    ThesisPillarVerdict,
    TranscriptAnalysis,
    TranscriptSignal,
)


def _widg_payloads() -> tuple[
    NormalizedFinancials, TranscriptAnalysis, FilingDiffAnalysis, InvestmentMemo
]:
    financials = NormalizedFinancials(
        ticker="WIDG",
        period="Q3 2026",
        gaap_operating_income=18.0,
        house_adjusted_ebit=18.0,
        house_free_cash_flow=13.5,
        adjustments=[
            AdjustmentLineItem(
                item_name="Stock-Based Compensation",
                amount_millions=55.5,
                treatment="DEDUCTED_AS_REAL_COST",
                rationale="SBC is a real recurring cost.",
                filing_citation="10-Q Note 7",
            ),
            AdjustmentLineItem(
                item_name="Restructuring & Workforce Optimization Charges",
                amount_millions=6.0,
                treatment="EXCLUDED",
                rationale="4th consecutive quarter of restructuring.",
                filing_citation="10-Q Note 9",
            ),
        ],
        accounting_red_flags=["SBC at 18.5% of revenue"],
        extra_metrics={
            "revenue_millions": 300.0,
            "ocf_millions": 82.0,
            "capex_millions": -5.0,
            "capitalized_software_millions": -8.0,
            "sbc_millions": 55.5,
        },
    )
    transcript = TranscriptAnalysis(
        ticker="WIDG",
        overall_tone_shift="STABLE",
        signals=[
            TranscriptSignal(
                topic="Net Dollar Retention",
                signal_type="BULLISH_CONFIRMATION",
                quote="driving Net Dollar Retention of 118.0%",
                speaker="Maya Brooks (CEO)",
                analytical_implication="NDR remains durable above 115%.",
            )
        ],
        unanswered_analyst_questions=[],
    )
    memo = InvestmentMemo(
        ticker="WIDG",
        executive_summary="Mixed pillar outcomes for WIDG.",
        overall_thesis_status="BROKEN",
        pillar_verdicts=[
            ThesisPillarVerdict(
                pillar_name="Durable 115%+ NDR",
                original_assumption="NDR >= 115%",
                status="INTACT",
                supporting_evidence=["118.0% NDR disclosed."],
                disconfirming_evidence=["None."],
                citations=["Q3 2026 Transcript"],
            ),
            ThesisPillarVerdict(
                pillar_name="Gross Margin Insulation",
                original_assumption="GAAP GM >= 76%",
                status="AT-RISK",
                supporting_evidence=["Pricing up +2.1% YoY."],
                disconfirming_evidence=["GAAP GM compressed to 75.1%."],
                citations=["10-Q Note 5"],
            ),
            ThesisPillarVerdict(
                pillar_name="Operating Leverage & True FCF Margin",
                original_assumption="House FCF margin > 20%",
                status="BROKEN",
                supporting_evidence=["GAAP EBIT positive at $18.0M."],
                disconfirming_evidence=["House FCF margin 4.5%; SBC 18.5%."],
                citations=["10-Q Item 2"],
            ),
        ],
        key_financial_takeaways=["House FCF is $13.5M (4.5% margin)."],
        recommended_follow_up_questions=["Timeline for H1 2027 GPU utilization normalization."],
    )
    filing_diff = FilingDiffAnalysis(
        ticker="WIDG",
        current_filing="10-Q (Period 2026-09-30, Filed 2026-10-29)",
        compared_filings=["10-Q (Period 2026-06-30, Filed 2026-07-30)"],
        overall_diff_risk="MODERATE",
        signals=[
            FilingDiffSignal(
                section="Part I, Item 2 — MD&A",
                change_type="DEMAND_LIQUIDITY_SHIFT",
                severity="MEDIUM",
                comparison_basis="Q3 2026 10-Q vs. Q2 2026 10-Q",
                prior_excerpt="GAAP gross margin expected to remain above 76%.",
                current_excerpt="Initial AI cluster provisioning reduced GAAP gross margin to 75.1%.",
                analytical_implication="Supports AT-RISK gross margin status.",
            )
        ],
        summary="Mixed WIDG filing changes with benign ASU cleanup and margin ramp commentary.",
    )
    return financials, transcript, filing_diff, memo


class _DeterministicMockLLM:
    def __init__(self) -> None:
        self._financials, self._transcript, self._filing_diff, self._memo = _widg_payloads()

    def with_structured_output(self, schema: type[BaseModel], **_kwargs: Any) -> Any:
        parent = self

        class _Runner:
            def invoke(self, _messages: list[Any]) -> BaseModel:
                if schema is NormalizedFinancials:
                    return parent._financials
                if schema is TranscriptAnalysis:
                    return parent._transcript
                if schema is FilingDiffAnalysis:
                    return parent._filing_diff
                if schema is InvestmentMemo:
                    return parent._memo
                raise AssertionError(f"Unexpected schema {schema}")

        return _Runner()


def test_run_research_progress_callback_monotonic_and_state_identical() -> None:
    events: list[tuple[int, str]] = []
    mock_llm = _DeterministicMockLLM()

    baseline_state = run_research("WIDG", llm=mock_llm)
    streamed_state = run_research(
        "WIDG",
        on_progress=lambda pct, msg: events.append((pct, msg)),
        llm=mock_llm,
    )

    assert len(events) >= len(NODE_PROGRESS) + 2
    assert events[0][0] == 5
    assert "WIDG" in events[0][1]
    assert events[-1][0] == 100

    percentages = [pct for pct, _msg in events]
    assert all(isinstance(pct, int) and isinstance(msg, str) and msg for pct, msg in events)
    assert all(earlier < later for earlier, later in itertools.pairwise(percentages))

    assert sorted(streamed_state["audit_trail"]) == sorted(baseline_state["audit_trail"])
    assert {k: v for k, v in streamed_state.items() if k != "audit_trail"} == {
        k: v for k, v in baseline_state.items() if k != "audit_trail"
    }


def test_run_research_show_progress_stdout_and_skipped_transcript(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        graph,
        "load_live_edgar_packet",
        lambda ticker, **_kw: {"filing_text": f"Live EDGAR packet for {ticker}", "source_filings": []},
    )
    mock_llm = _DeterministicMockLLM()

    state = run_research("LIVEPROGRESS", show_progress=True, llm=mock_llm)
    captured = capsys.readouterr().out

    assert state["errors"] == []
    assert state["transcript_analysis"] is None
    assert "[5%]" in captured
    assert "[20%]" in captured
    assert "Skipped earnings transcript analysis" in captured
    assert "[100%]" in captured
