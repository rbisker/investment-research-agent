"""Foundation unit tests for schemas, skill loader, deterministic tools, and fixtures."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from research_agent.schemas import (
    AdjustmentLineItem,
    FilingDiffAnalysis,
    FilingDiffSignal,
    InvestmentMemo,
    NormalizedFinancials,
    ResearchState,
    ThesisPillarVerdict,
    TranscriptAnalysis,
    TranscriptSignal,
)
from research_agent.skill_loader import (
    DEFAULT_SKILLS_DIR,
    get_skill_prompt,
    load_skill_catalog,
)
from research_agent.tools import (
    fetch_earnings_transcript,
    fetch_filing_excerpt,
    fetch_investment_thesis,
    verify_ebit_bridge,
)


def test_skill_catalog_parses_all_skills() -> None:
    catalog = load_skill_catalog(DEFAULT_SKILLS_DIR)

    expected_skills = {
        "non-gaap-adjustments",
        "earnings-red-flags",
        "thesis-pressure-test",
        "filing-redlines",
    }
    assert set(catalog.keys()) == expected_skills

    for skill_name in expected_skills:
        entry = catalog[skill_name]
        assert entry["name"] == skill_name
        assert isinstance(entry["description"], str) and len(entry["description"]) > 10
        assert isinstance(entry["body"], str) and len(entry["body"]) > 50
        assert entry["metadata"]["name"] == skill_name


def test_get_skill_prompt_returns_body_and_rejects_unknown() -> None:
    non_gaap_prompt = get_skill_prompt("non-gaap-adjustments")
    assert "Stock-Based Compensation" in non_gaap_prompt
    assert "2 of the past 8 quarters" in non_gaap_prompt
    assert "ASC 350-40" in non_gaap_prompt
    assert "ASC 985-20" in non_gaap_prompt

    earnings_prompt = get_skill_prompt("earnings-red-flags")
    assert "Prepared Remarks vs. Q&A" in earnings_prompt
    assert "WITHDRAWN_METRIC" in earnings_prompt

    diff_prompt = get_skill_prompt("filing-redlines")
    assert "NEW_RISK_FACTOR" in diff_prompt
    assert "STEALTH_KPI_REMOVAL" in diff_prompt
    assert "BENIGN_OR_PROCEDURAL" in diff_prompt

    thesis_prompt = get_skill_prompt("thesis-pressure-test")
    assert "INTACT" in thesis_prompt
    assert "AT-RISK" in thesis_prompt
    assert "BROKEN" in thesis_prompt

    with pytest.raises(KeyError, match="Unknown skill"):
        get_skill_prompt("non-existent-skill")


def test_fixture_tools_return_acme_documents() -> None:
    filing = fetch_filing_excerpt.invoke({"ticker": "ACME"})
    assert "Acme Cloud Systems" in filing
    assert "$42.0" in filing
    assert "fifth consecutive quarter" in filing

    transcript = fetch_earnings_transcript.invoke({"ticker": "acme"})
    assert "Elena Vance" in transcript
    assert "Marcus Chen" in transcript
    assert "Net Dollar Retention" in transcript

    thesis = fetch_investment_thesis.invoke({"ticker": "ACME"})
    assert "Pillar 1" in thesis
    assert "Pillar 2" in thesis
    assert "Pillar 3" in thesis

    with pytest.raises(FileNotFoundError):
        fetch_filing_excerpt.invoke({"ticker": "UNKNOWN_TICKER"})


def test_verify_ebit_bridge_exact_arithmetic() -> None:
    assert verify_ebit_bridge.invoke({"gaap_ebit": 10.5, "adjustments": [0.0, 0.0, 0.0]}) == 10.5
    assert verify_ebit_bridge.invoke({"gaap_ebit": 10.1, "adjustments": [20.2]}) == 30.3
    assert verify_ebit_bridge.invoke({"gaap_ebit": 15.0, "adjustments": [-2.5, 1.25]}) == 13.75
    assert verify_ebit_bridge.invoke({"gaap_ebit": 10.5, "adjustments": []}) == 10.5

    with pytest.raises(ValueError, match="finite"):
        verify_ebit_bridge.invoke({"gaap_ebit": float("nan"), "adjustments": [1.0]})


def test_pydantic_schemas_validate_sample_payloads() -> None:
    adjustment = AdjustmentLineItem(
        item_name="Stock-based compensation",
        amount_millions=42.0,
        treatment="DEDUCTED_AS_REAL_COST",
        rationale="SBC is a recurring real economic expense that dilutes shareholders.",
        filing_citation="10-Q Note 7 - Stock-Based Compensation",
    )

    financials = NormalizedFinancials(
        ticker="ACME",
        period="Q3 2026",
        gaap_operating_income=10.5,
        house_adjusted_ebit=10.5,
        house_free_cash_flow=-3.0,
        adjustments=[adjustment],
        accounting_red_flags=[
            "Restructuring recorded in 5 consecutive quarters",
            "DSO expanded from 55.5 to 63.0 days as AR grew +34.0% YoY vs +18.0% revenue",
        ],
        extra_metrics={"dso_days": 63.0, "rpo_yoy_pct": 11.9},
    )
    assert financials.extra_metrics["dso_days"] == 63.0

    signal = TranscriptSignal(
        topic="Net Dollar Retention",
        signal_type="EVASIVE_QA",
        quote="Rather than focusing on a single trailing point metric like NDR...",
        speaker="Marcus Chen (CFO)",
        analytical_implication="Refusal to disclose prior headline KPI suggests NDR fell below 115%.",
    )
    withdrawn_signal = TranscriptSignal(
        topic="Quarterly Subscriber Additions",
        signal_type="WITHDRAWN_METRIC",
        quote="Starting next year, we will no longer provide quarterly subscriber numbers.",
        speaker="Elena Vance (CEO)",
        analytical_implication="Discontinuing recurring unit KPI reduces visibility into subscriber churn.",
    )
    transcript_analysis = TranscriptAnalysis(
        ticker="ACME",
        overall_tone_shift="DETERIORATING",
        signals=[signal, withdrawn_signal],
        unanswered_analyst_questions=["What was exact Q3 2026 Net Dollar Retention?"],
    )

    verdict = ThesisPillarVerdict(
        pillar_name="Durable 115%+ Net Dollar Retention",
        original_assumption="Sustained NDR >= 115% with RPO matching revenue growth.",
        status="BROKEN",
        supporting_evidence=["Revenue grew +18.0% YoY in Q3 2026."],
        disconfirming_evidence=[
            "Management refused to disclose Q3 NDR in Q&A.",
            "RPO growth slowed to +11.9% YoY and Q4 guide implies ~15% growth.",
        ],
        citations=["Q3 2026 Transcript Q&A (Elena Vance)", "10-Q Item 1 Selected Metrics"],
    )
    memo = InvestmentMemo(
        ticker="ACME",
        executive_summary="Core bull thesis pillars are breaking under normalized scrutiny.",
        overall_thesis_status="BROKEN",
        pillar_verdicts=[verdict],
        key_financial_takeaways=["House FCF is -$3.0M after $42.0M SBC."],
        recommended_follow_up_questions=["Provide exact Q3 2026 NDR and cohort retention."],
    )

    diff_signal = FilingDiffSignal(
        section="Part II, Item 1A — Risk Factors",
        change_type="NEW_RISK_FACTOR",
        severity="MEDIUM",
        comparison_basis="Q3 2026 10-Q vs. FY2025 10-K",
        prior_excerpt=None,
        current_excerpt="Take-or-pay GPU capacity commitments may compress margins.",
        analytical_implication="Adds fixed-cost operating leverage risk.",
    )
    diff_analysis = FilingDiffAnalysis(
        ticker="ACME",
        current_filing="10-Q (Period 2026-09-30, Filed 2026-10-30)",
        compared_filings=["10-K (Period 2025-12-31, Filed 2026-02-20)"],
        overall_diff_risk="MODERATE",
        signals=[diff_signal],
        summary="New GPU capacity commitment risk added in Q3 10-Q.",
    )

    state: ResearchState = {
        "ticker": "ACME",
        "thesis_text": "Bull thesis",
        "financials": financials,
        "transcript_analysis": transcript_analysis,
        "filing_diff_analysis": diff_analysis,
        "final_memo": memo,
        "errors": [],
    }
    assert state["financials"] is not None
    assert state["transcript_analysis"] is not None
    assert state["filing_diff_analysis"] is not None
    assert state["final_memo"] is not None


def test_pydantic_schemas_reject_invalid_literals_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        AdjustmentLineItem(
            item_name="SBC",
            amount_millions=42.0,
            treatment="INVALID_TREATMENT",  # type: ignore[arg-type]
            rationale="Invalid",
            filing_citation="Note 7",
        )

    with pytest.raises(ValidationError):
        TranscriptSignal(
            topic="Subscriber Additions",
            signal_type="INVALID_SIGNAL_TYPE",  # type: ignore[arg-type]
            quote="No longer disclosing quarterly subscribers.",
            speaker="CEO",
            analytical_implication="Invalid literal check.",
        )

    with pytest.raises(ValidationError):
        FilingDiffSignal(
            section="Item 1A",
            change_type="INVALID_CHANGE_TYPE",  # type: ignore[arg-type]
            severity="MEDIUM",
            comparison_basis="Q3 vs Q2",
            current_excerpt="New risk.",
            analytical_implication="Invalid literal check.",
        )

    with pytest.raises(ValidationError):
        NormalizedFinancials(
            ticker="ACME",
            period="Q3 2026",
            gaap_operating_income=10.5,
            house_adjusted_ebit=10.5,
            house_free_cash_flow=-3.0,
            adjustments=[],
            accounting_red_flags=[],
            unexpected_field="should_fail",  # type: ignore[call-arg]
        )
