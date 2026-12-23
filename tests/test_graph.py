"""Unit and offline graph tests for Phase 2 multi-source tools, compute layer, and LangGraph."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pptx import Presentation
from pptx.util import Inches
from pydantic import BaseModel, ValidationError

from research_agent import graph, llm_client, tools
from research_agent.compute_financials import (
    apply_financial_overrides,
    compute_derived_metrics,
    compute_financials_node,
    enforce_house_addback_rules,
    override_adjustment_item,
    reclassify_adjustment,
    recompute_house_adjusted_ebit,
    recompute_house_free_cash_flow,
)
from research_agent.graph import build_research_graph, run_research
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
    derive_overall_thesis_status,
)
from research_agent.tools import (
    extract_document_text,
    fetch_earnings_transcript,
    fetch_filing_diff,
    fetch_filing_excerpt,
    fetch_financial_documents,
    fetch_investment_thesis,
    fetch_ir_presentation,
    fetch_press_release,
    load_financial_documents,
    read_optional_filing_diff,
)


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _create_test_pdf(path: Path, pages_text: list[str]) -> None:
    """Create a minimal valid multi-page PDF without external PDF-writing dependencies."""
    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Font
    page_obj_nums = [4 + i * 2 for i in range(len(pages_text))]
    kids_str = " ".join(f"{num} 0 R" for num in page_obj_nums)

    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(
        f"<< /Type /Pages /Kids [{kids_str}] /Count {len(pages_text)} >>".encode("ascii")
    )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for idx, text in enumerate(pages_text):
        page_num = 4 + idx * 2
        content_num = page_num + 1
        stream_body = f"BT /F1 12 Tf 72 720 Td ({_pdf_escape(text)}) Tj ET".encode("latin-1")
        page_obj = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_num} 0 R >>"
        ).encode("ascii")
        content_obj = (
            f"<< /Length {len(stream_body)} >>\nstream\n".encode("ascii")
            + stream_body
            + b"\nendstream"
        )
        objects.append(page_obj)
        objects.append(content_obj)

    pdf_parts = [b"%PDF-1.4\n"]
    offsets = [0]
    for obj_id, obj_bytes in enumerate(objects, start=1):
        offsets.append(sum(len(p) for p in pdf_parts))
        pdf_parts.append(f"{obj_id} 0 obj\n".encode("ascii") + obj_bytes + b"\nendobj\n")

    xref_offset = sum(len(p) for p in pdf_parts)
    xref_lines = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")]
    for offset in offsets[1:]:
        xref_lines.append(f"{offset:010d} 00000 n \n".encode("ascii"))

    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode("ascii")

    path.write_bytes(b"".join(pdf_parts + xref_lines + [trailer]))


def _create_test_pptx(path: Path) -> None:
    """Create a 2-slide PPTX deck with text, a table, and speaker notes."""
    prs = Presentation()
    blank_layout = prs.slide_layouts[1]

    slide1 = prs.slides.add_slide(blank_layout)
    slide1.shapes.title.text = "Q3 2026 Financial Highlights"
    slide1.placeholders[1].text = "Revenue reached $236.0M (+18.0% YoY)"
    slide1.notes_slide.notes_text_frame.text = "CEO note: emphasize enterprise demand."

    slide2 = prs.slides.add_slide(prs.slide_layouts[5])
    slide2.shapes.title.text = "Non-GAAP Bridge"
    table = slide2.shapes.add_table(2, 2, Inches(1), Inches(2), Inches(6), Inches(1.5)).table
    table.cell(0, 0).text = "Metric"
    table.cell(0, 1).text = "Q3 2026"
    table.cell(1, 0).text = "Adjusted EBITDA"
    table.cell(1, 1).text = "$68.0M"
    slide2.notes_slide.notes_text_frame.text = "CFO note: bridge excludes $42.0M SBC."

    prs.save(str(path))


def _sample_financials(
    *,
    sbc_treatment: str = "DEDUCTED_AS_REAL_COST",
    restructuring_treatment: str = "EXCLUDED",
    house_ebit: float = 10.5,
) -> NormalizedFinancials:
    return NormalizedFinancials(
        ticker="ACME",
        period="Q3 2026",
        gaap_operating_income=10.5,
        house_adjusted_ebit=house_ebit,
        house_free_cash_flow=-3.0,
        adjustments=[
            AdjustmentLineItem(
                item_name="Stock-Based Compensation",
                amount_millions=42.0,
                treatment=sbc_treatment,  # type: ignore[arg-type]
                rationale="SBC is a recurring real economic expense.",
                filing_citation="10-Q Note 7",
            ),
            AdjustmentLineItem(
                item_name="Restructuring & Transformation Charges",
                amount_millions=8.0,
                treatment=restructuring_treatment,  # type: ignore[arg-type]
                rationale="5th consecutive quarter of restructuring.",
                filing_citation="10-Q Note 9",
            ),
            AdjustmentLineItem(
                item_name="Amortization of Capitalized Internal-Use Software",
                amount_millions=4.5,
                treatment="EXCLUDED",
                rationale="Excluded under ASC 350-40 normalization.",
                filing_citation="10-Q Note 5",
            ),
        ],
        accounting_red_flags=["DSO expanded from 55.5 to 63.0 days"],
        extra_metrics={"revenue_millions": 236.0, "dso_days": 63.0, "prior_dso_days": 55.5},
    )


def _sample_transcript_analysis() -> TranscriptAnalysis:
    return TranscriptAnalysis(
        ticker="ACME",
        overall_tone_shift="DETERIORATING",
        signals=[
            TranscriptSignal(
                topic="Net Dollar Retention",
                signal_type="WITHDRAWN_METRIC",
                quote="we aren't breaking out exact NDR quarterly going forward",
                speaker="Elena Vance (CEO)",
                analytical_implication="Discontinuing quarterly NDR reporting signals NDR slipped below 115%.",
            )
        ],
        unanswered_analyst_questions=["What was exact Q3 2026 NDR?"],
    )


def _sample_filing_diff() -> FilingDiffAnalysis:
    return FilingDiffAnalysis(
        ticker="ACME",
        current_filing="10-Q (Period 2026-09-30, Filed 2026-10-30)",
        compared_filings=["10-Q (Period 2026-06-30, Filed 2026-07-31)"],
        overall_diff_risk="ELEVATED",
        signals=[
            FilingDiffSignal(
                section="Part I, Item 2 — MD&A",
                change_type="STEALTH_KPI_REMOVAL",
                severity="HIGH",
                comparison_basis="Q3 2026 10-Q vs. Q2 2026 10-Q",
                prior_excerpt="Our Net Dollar Retention (NDR) rate for the three months ended June 30, 2026 was 116.4%.",
                current_excerpt="[REMOVED]",
                analytical_implication="Quiet removal of quarterly NDR corroborates weakening retention.",
            )
        ],
        summary="Removed quantitative NDR disclosure and extended installment billing terms.",
    )


def _sample_memo() -> InvestmentMemo:
    return InvestmentMemo(
        ticker="ACME",
        executive_summary="Thesis pillars are breaking under normalized scrutiny.",
        overall_thesis_status="BROKEN",
        pillar_verdicts=[
            ThesisPillarVerdict(
                pillar_name="Durable 115%+ NDR",
                original_assumption="NDR >= 115%",
                status="BROKEN",
                supporting_evidence=["Revenue grew +18.0% YoY"],
                disconfirming_evidence=["NDR disclosure withdrawn in Q&A"],
                citations=["Q3 2026 Transcript Q&A"],
            )
        ],
        key_financial_takeaways=["House adjusted EBIT is $10.5M vs management $65.0M."],
        recommended_follow_up_questions=["Provide exact Q3 2026 NDR."],
    )


# ---------------------------------------------------------------------------
# 1. Deterministic Compute Layer Tests
# ---------------------------------------------------------------------------


def test_recompute_ebit_and_fcf_exact_decimal_behavior() -> None:
    adjustments = [
        AdjustmentLineItem(
            item_name="One-time litigation settlement",
            amount_millions=0.2,
            treatment="ADDED_BACK",
            rationale="Truly non-recurring legal expense.",
            filing_citation="10-Q Note 12",
        ),
        AdjustmentLineItem(
            item_name="Stock-Based Compensation",
            amount_millions=15.0,
            treatment="DEDUCTED_AS_REAL_COST",
            rationale="Real economic cost ($0 EBIT bridge impact from GAAP EBIT).",
            filing_citation="10-Q Note 7",
        ),
        AdjustmentLineItem(
            item_name="Recurring restructuring",
            amount_millions=8.0,
            treatment="EXCLUDED",
            rationale="Disallowed recurring restructuring ($0 EBIT bridge impact).",
            filing_citation="10-Q Note 9",
        ),
    ]
    # Classic float trap: 0.1 + 0.2 == 0.30000000000000004 in naive float math
    ebit = recompute_house_adjusted_ebit(0.1, adjustments)
    assert ebit == 0.3
    assert repr(ebit) == "0.3"

    # Negative reversal/gain credit marked ADDED_BACK reduces house_adjusted_ebit
    credit_adjustments = [
        *adjustments,
        AdjustmentLineItem(
            item_name="One-time legal insurance recovery",
            amount_millions=-0.1,
            treatment="ADDED_BACK",
            rationale="Exclude non-recurring gain credit from normalized EBIT.",
            filing_citation="10-Q Note 12",
        ),
    ]
    assert recompute_house_adjusted_ebit(0.1, credit_adjustments) == 0.2

    # Standard GAAP Cash Flow Statement outflows (negative CapEx & capitalized software)
    fcf = recompute_house_free_cash_flow(
        operating_cash_flow=52.0,
        capex=-4.0,
        sbc=42.0,
        capitalized_software=-9.0,
    )
    assert fcf == -3.0

    # Rare net asset disposal inflow (+capex) and Decimal precision
    disposal_fcf = recompute_house_free_cash_flow(
        operating_cash_flow=52.0,
        capex=1.5,
        sbc=42.0,
        capitalized_software=-9.0,
    )
    assert disposal_fcf == 2.5

    # Rare net SBC forfeiture reversal (negative sbc line in GAAP OCF): 50 - 4 - 5 - (-2) = 43
    reversal_fcf = recompute_house_free_cash_flow(
        operating_cash_flow=50.0,
        capex=-4.0,
        sbc=-2.0,
        capitalized_software=-5.0,
    )
    assert reversal_fcf == 43.0

    # Exact Decimal FCF arithmetic without float drift
    decimal_fcf = recompute_house_free_cash_flow(
        operating_cash_flow=0.3,
        capex=-0.1,
        sbc=-0.2,
        capitalized_software=-0.1,
    )
    assert decimal_fcf == 0.3
    assert repr(decimal_fcf) == "0.3"


def test_apply_financial_overrides_signed_cash_flow_and_reversals() -> None:
    base = _sample_financials()
    updated, audit_trail = apply_financial_overrides(
        base,
        overrides={
            "ocf_millions": 50.0,
            "capex_millions": -4.0,
            "capitalized_software_millions": -5.0,
            "sbc_millions": -2.0,
        },
    )
    assert updated.house_free_cash_flow == 43.0
    assert updated.extra_metrics["sbc_millions"] == -2.0
    assert any("house_free_cash_flow" in msg for msg in audit_trail)


def test_enforce_house_rules_and_override_manipulation() -> None:
    bad_llm_financials = _sample_financials(
        sbc_treatment="ADDED_BACK",
        house_ebit=52.5,  # Wrongly added back $42M SBC
    )
    cleaned, rule_audit = enforce_house_addback_rules(bad_llm_financials.adjustments)
    assert cleaned[0].treatment == "DEDUCTED_AS_REAL_COST"
    assert any("House rule enforced" in msg for msg in rule_audit)

    # Direct override & reclassification helpers
    overridden, audit1 = override_adjustment_item(
        cleaned,
        "Restructuring & Transformation Charges",
        amount_millions=8.25,
        treatment="ADDED_BACK",
    )
    assert overridden[1].amount_millions == 8.25
    assert overridden[1].treatment == "ADDED_BACK"
    assert "[Programmatic Override:" in overridden[1].rationale
    assert len(audit1) == 1

    reclassified, audit2 = reclassify_adjustment(
        overridden,
        "Restructuring & Transformation Charges",
        "EXCLUDED",
    )
    assert reclassified[1].treatment == "EXCLUDED"
    assert len(audit2) == 1

    with pytest.raises(KeyError):
        override_adjustment_item(cleaned, "Nonexistent Line Item", amount_millions=1.0)


def test_apply_financial_overrides_and_derived_metrics() -> None:
    base = _sample_financials(house_ebit=99.9)  # Stale/incorrect LLM math
    updated, audit_trail = apply_financial_overrides(
        base,
        overrides={
            "adjustment_overrides": {
                "Restructuring & Transformation Charges": {
                    "treatment": "ADDED_BACK",
                    "amount_millions": 8.0,
                }
            },
            "add_adjustments": [
                {
                    "item_name": "One-time Patent Settlement",
                    "amount_millions": 1.5,
                    "treatment": "ADDED_BACK",
                }
            ],
            "ar_yoy_pct": 34.0,
            "revenue_yoy_pct": 18.0,
        },
    )

    # 10.5 GAAP + 8.0 Restructuring + 1.5 Settlement = 20.0
    assert updated.house_adjusted_ebit == 20.0
    assert updated.extra_metrics["sbc_millions"] == 42.0
    assert updated.extra_metrics["sbc_pct_of_revenue"] == 17.8
    assert updated.extra_metrics["dso_delta_days"] == 7.5
    assert updated.extra_metrics["ar_vs_revenue_growth_spread_bps"] == 1600.0
    assert updated.extra_metrics["ebit_adjustment_delta"] == 9.5
    assert any("Recomputed house_adjusted_ebit" in msg for msg in audit_trail)
    assert any(flag.startswith("[Audit]") for flag in updated.accounting_red_flags)


def test_compute_financials_node_handles_overrides_and_none_state() -> None:
    missing_result = compute_financials_node(
        {
            "ticker": "ACME",
            "thesis_text": "",
            "financials": None,
            "transcript_analysis": None,
            "final_memo": None,
            "errors": [],
        }
    )
    assert len(missing_result["errors"]) == 1
    assert "skipped" in missing_result["errors"][0]

    # Verify compute_financials_node fixes bad LLM EBIT and applies overrides
    llm_financials = _sample_financials(sbc_treatment="ADDED_BACK", house_ebit=52.5)
    state: ResearchState = {
        "ticker": "ACME",
        "thesis_text": "",
        "financial_overrides": {"adjustment_overrides": {"Restructuring": "ADDED_BACK"}},
        "financials": llm_financials,
        "transcript_analysis": None,
        "final_memo": None,
        "errors": [],
    }
    node_output = compute_financials_node(state)
    finalized: NormalizedFinancials = node_output["financials"]
    # SBC coerced to DEDUCTED_AS_REAL_COST, Restructuring overridden to ADDED_BACK => 10.5 + 8.0
    assert finalized.house_adjusted_ebit == 18.5
    assert finalized.adjustments[0].treatment == "DEDUCTED_AS_REAL_COST"
    assert compute_derived_metrics(finalized)["total_allowed_addbacks"] == 8.0


# ---------------------------------------------------------------------------
# 2. Multi-Format & Multi-Source Tools Tests
# ---------------------------------------------------------------------------


def test_extract_md_pdf_and_pptx_formats(tmp_path: Path) -> None:
    md_path = tmp_path / "10q_excerpt.md"
    md_path.write_text("# 10-Q Excerpt\nRevenue $236.0M", encoding="utf-8")
    assert "Revenue $236.0M" in extract_document_text(md_path)

    pdf_path = tmp_path / "press_release.pdf"
    _create_test_pdf(
        pdf_path,
        [
            "ACME Q3 2026 Press Release Revenue 236M",
            "Reconciliation Table GAAP EBIT 10.5M",
        ],
    )
    pdf_text = extract_document_text(pdf_path)
    assert "[Page 1]" in pdf_text
    assert "ACME Q3 2026 Press Release Revenue 236M" in pdf_text
    assert "[Page 2]" in pdf_text
    assert "Reconciliation Table GAAP EBIT 10.5M" in pdf_text

    pptx_path = tmp_path / "ir_presentation.pptx"
    _create_test_pptx(pptx_path)
    pptx_text = extract_document_text(pptx_path)
    assert "[Slide 1]" in pptx_text
    assert "Q3 2026 Financial Highlights" in pptx_text
    assert "CEO note: emphasize enterprise demand." in pptx_text
    assert "[Slide 2]" in pptx_text
    assert "[Table]" in pptx_text
    assert "Adjusted EBITDA | $68.0M" in pptx_text
    assert "[Speaker Notes]" in pptx_text
    assert "CFO note: bridge excludes $42.0M SBC." in pptx_text


def test_acme_optional_documents_degrade_gracefully() -> None:
    pr_note = fetch_press_release.invoke({"ticker": "ACME"})
    ir_note = fetch_ir_presentation.invoke({"ticker": "ACME"})
    combined = fetch_financial_documents.invoke({"ticker": "ACME"})

    assert "[INFO]" in pr_note
    assert "[INFO]" in ir_note
    assert "Acme Cloud Systems" in combined
    assert "[INFO]" in combined


def test_multi_source_loading_combines_md_pdf_and_pptx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    beta_dir = tmp_path / "beta"
    beta_dir.mkdir()
    (beta_dir / "10k_excerpt.md").write_text("Beta Corp 10-K Annual Filing", encoding="utf-8")
    _create_test_pdf(beta_dir / "8k_item_2_02.pdf", ["Form 8-K Item 2.02 Release"])
    _create_test_pptx(beta_dir / "exhibit_99_2.pptx")

    loaded = load_financial_documents("BETA", fixtures_dir=tmp_path)
    assert len(loaded["sec_filings"]) == 1
    assert loaded["press_release"] is not None
    assert loaded["ir_presentation"] is not None
    assert loaded["missing_optional_notes"] == []
    assert "Beta Corp 10-K Annual Filing" in loaded["combined_text"]
    assert "[Page 1]" in loaded["combined_text"]
    assert "[Slide 1]" in loaded["combined_text"]

    monkeypatch.setattr(tools, "DEFAULT_FIXTURES_DIR", tmp_path)
    assert "Beta Corp 10-K Annual Filing" in fetch_filing_excerpt.invoke({"ticker": "BETA"})
    assert "[Page 1]" in fetch_press_release.invoke({"ticker": "BETA"})
    assert "[Slide 2]" in fetch_ir_presentation.invoke({"ticker": "BETA"})


# ---------------------------------------------------------------------------
# 3. LangGraph Topology, Parallel Execution & Fallback Tests
# ---------------------------------------------------------------------------


class _SchemaAwareMockRunnable:
    def __init__(self, payload: BaseModel) -> None:
        self._payload = payload

    def invoke(self, _messages: list[Any]) -> BaseModel:
        return self._payload


class _MockResearchLLM:
    """Deterministic mock LLM supporting structured outputs and call tracking."""

    def __init__(
        self,
        *,
        financials: NormalizedFinancials | None = None,
        transcript: TranscriptAnalysis | None = None,
        filing_diff: FilingDiffAnalysis | None = None,
        memo: InvestmentMemo | None = None,
        reject_strict_schema: bool = False,
        fail_transcript: bool = False,
        fail_all_structured_for_memo: bool = False,
    ) -> None:
        self.financials = financials or _sample_financials()
        self.transcript = transcript or _sample_transcript_analysis()
        self.filing_diff = filing_diff or _sample_filing_diff()
        self.memo = memo or _sample_memo()
        self.reject_strict_schema = reject_strict_schema
        self.fail_transcript = fail_transcript
        self.fail_all_structured_for_memo = fail_all_structured_for_memo
        self.calls: list[str] = []
        self.memo_inputs: list[str] = []

    def with_structured_output(self, schema: type[BaseModel], **kwargs: Any) -> Any:
        method = kwargs.get("method")
        if self.reject_strict_schema and method is None:
            raise ValueError("Model rejected strict additionalProperties in json_schema.")

        if schema is NormalizedFinancials:
            self.calls.append(f"NormalizedFinancials:{method or 'default'}")
            return _SchemaAwareMockRunnable(self.financials)

        if schema is TranscriptAnalysis:
            if self.fail_transcript:
                raise RuntimeError("Simulated transcript LLM outage")
            self.calls.append(f"TranscriptAnalysis:{method or 'default'}")
            return _SchemaAwareMockRunnable(self.transcript)

        if schema is FilingDiffAnalysis:
            self.calls.append(f"FilingDiffAnalysis:{method or 'default'}")
            return _SchemaAwareMockRunnable(self.filing_diff)

        if schema is InvestmentMemo:
            if self.fail_all_structured_for_memo:
                raise ValueError("additionalProperties unsupported for tool schema")
            self.calls.append(f"InvestmentMemo:{method or 'default'}")
            parent = self

            class _MemoCaptureRunnable:
                def invoke(self, messages: list[Any]) -> InvestmentMemo:
                    parent.memo_inputs.append("\n".join(str(m.content) for m in messages))
                    return parent.memo

            return _MemoCaptureRunnable()

        raise ValueError(f"Unexpected schema {schema}")

    def invoke(self, messages: list[Any]) -> Any:
        self.calls.append("raw_json_invoke")
        self.memo_inputs.append("\n".join(str(m.content) for m in messages))

        class _RawAIMessage:
            def __init__(self, content: str) -> None:
                self.content = content

        return _RawAIMessage(f"```json\n{self.memo.model_dump_json()}\n```")


def test_graph_topology_has_parallel_fan_out_and_barrier_fan_in() -> None:
    compiled = build_research_graph()
    drawable = compiled.get_graph()
    edges = {(edge.source, edge.target) for edge in drawable.edges}

    assert ("__start__", "financial_analysis_node") in edges
    assert ("__start__", "transcript_analysis_node") in edges
    assert ("__start__", "filing_diff_node") in edges
    assert ("financial_analysis_node", "compute_financials_node") in edges
    assert ("compute_financials_node", "thesis_synthesis_node") in edges
    assert ("transcript_analysis_node", "thesis_synthesis_node") in edges
    assert ("filing_diff_node", "thesis_synthesis_node") in edges
    assert ("thesis_synthesis_node", "__end__") in edges


def test_run_research_acme_parallel_compute_and_single_fan_in() -> None:
    # LLM intentionally emits wrong house_adjusted_ebit (52.5) & SBC as ADDED_BACK;
    # compute_financials_node must fix it before thesis_synthesis_node runs.
    mock_llm = _MockResearchLLM(
        financials=_sample_financials(sbc_treatment="ADDED_BACK", house_ebit=52.5),
    )

    final_state = run_research(
        "ACME",
        financial_overrides={"adjustment_overrides": {"Restructuring": "ADDED_BACK"}},
        llm=mock_llm,
    )

    assert final_state["errors"] == []
    assert final_state["source_filings"] == []
    assert final_state["financials"] is not None
    assert final_state["financials"].house_adjusted_ebit == 18.5
    assert final_state["transcript_analysis"] is not None
    assert final_state["filing_diff_analysis"] is not None
    assert final_state["final_memo"] is not None
    assert "Pillar 1" in final_state["thesis_text"]

    # Confirm thesis_synthesis_node ran exactly once after compute_financials_node
    memo_calls = [c for c in mock_llm.calls if c.startswith("InvestmentMemo")]
    assert len(memo_calls) == 1
    assert '"house_adjusted_ebit": 18.5' in mock_llm.memo_inputs[0]
    assert "STEALTH_KPI_REMOVAL" in mock_llm.memo_inputs[0]


def test_structured_output_fallback_and_raw_json_recovery() -> None:
    # Rejects default json_schema (additionalProperties), succeeds via function_calling,
    # and falls back to raw JSON for InvestmentMemo.
    mock_llm = _MockResearchLLM(
        reject_strict_schema=True,
        fail_all_structured_for_memo=True,
    )

    final_state = run_research("ACME", llm=mock_llm)
    assert final_state["errors"] == []
    assert final_state["source_filings"] == []
    assert final_state["financials"] is not None
    assert final_state["transcript_analysis"] is not None
    assert final_state["filing_diff_analysis"] is not None
    assert final_state["final_memo"] is not None
    assert "NormalizedFinancials:function_calling" in mock_llm.calls
    assert "TranscriptAnalysis:function_calling" in mock_llm.calls
    assert "FilingDiffAnalysis:function_calling" in mock_llm.calls
    assert "raw_json_invoke" in mock_llm.calls


def test_graph_records_readable_error_without_crashing() -> None:
    mock_llm = _MockResearchLLM(fail_transcript=True)
    final_state = run_research("ACME", llm=mock_llm)

    assert final_state["transcript_analysis"] is None
    assert final_state["financials"] is not None
    assert final_state["final_memo"] is not None
    assert len(final_state["errors"]) == 1
    assert "transcript_analysis_node failed" in final_state["errors"][0]
    assert "Simulated transcript LLM outage" in final_state["errors"][0]


# ---------------------------------------------------------------------------
# 4. Thesis Status ("AT-RISK"), Roll-Up Rules & WIDG Mixed Fixture Tests
# ---------------------------------------------------------------------------


def _make_verdict(pillar_name: str, status: str) -> ThesisPillarVerdict:
    return ThesisPillarVerdict(
        pillar_name=pillar_name,
        original_assumption=f"Assumption for {pillar_name}",
        status=status,  # type: ignore[arg-type]
        supporting_evidence=["Supporting observation"],
        disconfirming_evidence=["Disconfirming observation"],
        citations=["10-Q Item 1"],
    )


def test_thesis_status_at_risk_validation_and_overall_rollup_rule() -> None:
    at_risk_verdict = _make_verdict("Gross Margin Insulation", "AT-RISK")
    assert at_risk_verdict.status == "AT-RISK"

    with pytest.raises(ValidationError):
        _make_verdict("Invalid Status Pillar", "WEAKENING")

    with pytest.raises(ValidationError):
        InvestmentMemo(
            ticker="WIDG",
            executive_summary="Invalid literal test",
            overall_thesis_status="NEEDS_REVIEW",  # type: ignore[arg-type]
            pillar_verdicts=[at_risk_verdict],
            key_financial_takeaways=["Takeaway"],
            recommended_follow_up_questions=["Question"],
        )

    intact_verdict = _make_verdict("Durable 115%+ NDR", "INTACT")
    broken_verdict = _make_verdict("Operating Leverage & True FCF", "BROKEN")

    assert derive_overall_thesis_status([intact_verdict, at_risk_verdict, broken_verdict]) == "BROKEN"
    assert derive_overall_thesis_status([intact_verdict, at_risk_verdict]) == "AT-RISK"
    assert derive_overall_thesis_status([intact_verdict]) == "INTACT"

    # InvestmentMemo validator deterministically enforces roll-up even if initial literal drifts
    mixed_broken_memo = InvestmentMemo(
        ticker="WIDG",
        executive_summary="Mixed outcomes with Pillar 3 broken.",
        overall_thesis_status="INTACT",
        pillar_verdicts=[intact_verdict, at_risk_verdict, broken_verdict],
        key_financial_takeaways=["House FCF margin is 4.5%."],
        recommended_follow_up_questions=["When will SBC fall below 15%?"],
    )
    assert mixed_broken_memo.overall_thesis_status == "BROKEN"

    mixed_at_risk_memo = InvestmentMemo(
        ticker="WIDG",
        executive_summary="No broken pillars, one AT-RISK pillar.",
        overall_thesis_status="INTACT",
        pillar_verdicts=[intact_verdict, at_risk_verdict],
        key_financial_takeaways=["GAAP GM compressed to 75.1%."],
        recommended_follow_up_questions=["Will H1 2027 GPU optimization restore 76% GM?"],
    )
    assert mixed_at_risk_memo.overall_thesis_status == "AT-RISK"


def test_widg_fixture_loading_and_mixed_end_to_end_pipeline() -> None:
    filing = fetch_filing_excerpt.invoke({"ticker": "WIDG"})
    transcript = fetch_earnings_transcript.invoke({"ticker": "widg"})
    thesis = fetch_investment_thesis.invoke({"ticker": "WIDG"})
    combined = fetch_financial_documents.invoke({"ticker": "WIDG"})

    assert "Widget Cloud Co." in filing
    assert "75.1%" in filing
    assert "18.5%" in filing
    assert "118.0%" in transcript
    assert "Hannah Kim" in transcript
    assert "Pillar 1: Durable 115%+ Net Dollar Retention" in thesis
    assert "Pillar 2: Gross Margin Insulation" in thesis
    assert "Pillar 3: Operating Leverage" in thesis
    assert "[INFO]" in combined  # Optional press release / IR deck absent

    widg_financials = NormalizedFinancials(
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
                rationale="SBC is 18.5% of revenue and a real economic expense.",
                filing_citation="10-Q Note 7",
            ),
            AdjustmentLineItem(
                item_name="Restructuring & Workforce Optimization Charges",
                amount_millions=6.0,
                treatment="EXCLUDED",
                rationale="4th consecutive quarter of restructuring (>= 2 of past 8 quarters).",
                filing_citation="10-Q Note 9",
            ),
            AdjustmentLineItem(
                item_name="Amortization of Capitalized Internal-Use Software",
                amount_millions=4.5,
                treatment="EXCLUDED",
                rationale="Excluded under ASC 350-40 normalization.",
                filing_citation="10-Q Note 5",
            ),
        ],
        accounting_red_flags=[
            "SBC surged to 18.5% of revenue ($55.5M), breaching 15% threshold.",
            "Restructuring recorded in 4 consecutive quarters ($6.0M in Q3 2026).",
        ],
        extra_metrics={
            "revenue_millions": 300.0,
            "ndr_pct": 118.0,
            "rpo_yoy_pct": 22.0,
            "revenue_yoy_pct": 20.0,
            "gaap_gross_margin_pct": 75.1,
            "dso_days": 48.5,
            "prior_dso_days": 49.1,
            "ocf_millions": 82.0,
            "capex_millions": -5.0,
            "capitalized_software_millions": -8.0,
            "sbc_millions": 55.5,
        },
    )

    widg_transcript = TranscriptAnalysis(
        ticker="WIDG",
        overall_tone_shift="STABLE",
        signals=[
            TranscriptSignal(
                topic="Net Dollar Retention",
                signal_type="BULLISH_CONFIRMATION",
                quote="driving Net Dollar Retention of 118.0%, up 100 basis points from 117.0% a year ago",
                speaker="Maya Brooks (CEO)",
                analytical_implication="Confirms durable 115%+ NDR with transparent disclosure.",
            ),
            TranscriptSignal(
                topic="GAAP Gross Margin",
                signal_type="HEDGING_LANGUAGE",
                quote="near-term AI workload mix could keep GAAP gross margin around the 75% level",
                speaker="Daniel Park (CFO)",
                analytical_implication="Approaching 74.5% break trigger though pricing remains firm.",
            ),
        ],
        unanswered_analyst_questions=[],
    )

    widg_memo = InvestmentMemo(
        ticker="WIDG",
        executive_summary="Pillar 1 intact, Pillar 2 at risk, Pillar 3 broken on SBC/FCF.",
        overall_thesis_status="AT-RISK",  # Should roll up deterministically to BROKEN
        pillar_verdicts=[
            _make_verdict("Durable 115%+ NDR", "INTACT"),
            _make_verdict("Gross Margin Insulation", "AT-RISK"),
            _make_verdict("Operating Leverage & True FCF Margin", "BROKEN"),
        ],
        key_financial_takeaways=[
            "House FCF is $13.5M (4.5% margin) vs management Adjusted FCF of $83.0M (27.7%).",
            "SBC reached 18.5% of revenue ($55.5M).",
        ],
        recommended_follow_up_questions=[
            "Provide timeline for H1 2027 GPU utilization normalization.",
        ],
    )

    widg_diff = FilingDiffAnalysis(
        ticker="WIDG",
        current_filing="10-Q (Period 2026-09-30, Filed 2026-10-29)",
        compared_filings=["10-Q (Period 2026-06-30, Filed 2026-07-30)"],
        overall_diff_risk="MODERATE",
        signals=[
            FilingDiffSignal(
                section="Note 2 — Basis of Presentation & Recent Accounting Pronouncements",
                change_type="BENIGN_OR_PROCEDURAL",
                severity="INFORMATIONAL",
                comparison_basis="Q3 2026 10-Q vs. Q2 2026 10-Q",
                prior_excerpt="Evaluating ASU 2023-09.",
                current_excerpt="Adopted ASU 2023-09 with no impact on revenue or cash flows.",
                analytical_implication="Routine compliance update; does not warrant downgrading any pillar.",
            ),
            FilingDiffSignal(
                section="Part I, Item 2 — MD&A",
                change_type="DEMAND_LIQUIDITY_SHIFT",
                severity="MEDIUM",
                comparison_basis="Q3 2026 10-Q vs. Q2 2026 10-Q",
                prior_excerpt="GAAP gross margin expected comfortably above 76%.",
                current_excerpt="AI inference provisioning reduced GAAP gross margin to 75.1%.",
                analytical_implication="Supports AT-RISK Pillar 2 status.",
            ),
        ],
        summary="Benign ASU adoption + AI margin ramp commentary.",
    )

    mock_llm = _MockResearchLLM(
        financials=widg_financials,
        transcript=widg_transcript,
        filing_diff=widg_diff,
        memo=widg_memo,
    )
    final_state = run_research(
        "WIDG",
        financial_overrides={
            "ocf_millions": 82.0,
            "capex_millions": -5.0,
            "capitalized_software_millions": -8.0,
            "sbc_millions": 55.5,
        },
        llm=mock_llm,
    )

    assert final_state["errors"] == []
    assert final_state["source_filings"] == []
    assert final_state["filing_diff_analysis"] is not None
    assert "BENIGN_OR_PROCEDURAL" in mock_llm.memo_inputs[0]
    assert final_state["financials"] is not None
    assert final_state["financials"].house_adjusted_ebit == 18.0
    assert final_state["financials"].house_free_cash_flow == 13.5
    assert final_state["financials"].extra_metrics["house_fcf_margin_pct"] == 4.5
    assert final_state["financials"].extra_metrics["sbc_pct_of_revenue"] == 18.5
    assert final_state["financials"].extra_metrics["dso_delta_days"] == -0.6
    assert final_state["final_memo"] is not None
    assert final_state["final_memo"].source_filings == []
    assert final_state["final_memo"].transcript_metadata is not None
    assert final_state["final_memo"].transcript_metadata.quarter == "Q3 2026"
    assert final_state["final_memo"].transcript_metadata.transcript_date == "2026-10-28"
    assert any("2026-10-28" in entry for entry in final_state["audit_trail"])
    statuses = [v.status for v in final_state["final_memo"].pillar_verdicts]
    assert statuses == ["INTACT", "AT-RISK", "BROKEN"]
    assert final_state["final_memo"].overall_thesis_status == "BROKEN"


def test_quarterly_takeaway_mode_when_thesis_text_empty() -> None:
    # 1. Schema permits empty pillar_verdicts (default_factory) and UNSPECIFIED status
    default_memo = InvestmentMemo(
        ticker="LIVE",
        executive_summary="Clean quarterly earnings quality summary.",
        overall_thesis_status="UNSPECIFIED",
        key_financial_takeaways=[
            "GAAP EBIT $40.0M vs Management Non-GAAP $85.0M (10-Q Item 2).",
        ],
        recommended_follow_up_questions=["Clarify H2 GPU capex cadence."],
    )
    assert default_memo.pillar_verdicts == []
    assert default_memo.overall_thesis_status == "UNSPECIFIED"

    # 2. _thesis_synthesis_node safeguard clears fabricated pillars if thesis_text is empty
    fabricated_llm_memo = InvestmentMemo(
        ticker="LIVE",
        executive_summary="Strong revenue growth offset by SBC dilution (10-Q Note 7).",
        overall_thesis_status="INTACT",
        pillar_verdicts=[_make_verdict("Fabricated Pillar", "INTACT")],
        key_financial_takeaways=[
            "GAAP Operating Income was $10.5M vs. House EBIT $10.5M (10-Q Item 1).",
            "SBC was $42.0M or 17.8% of revenue (10-Q Note 7).",
            "Restructuring appeared in 5 consecutive quarters (10-Q Note 9).",
            "ASC 350-40 capitalized software additions rose 63.6% YoY (10-Q Note 5).",
            "DSO expanded 7.5 days to 63.0 days (10-Q Note 11).",
        ],
        recommended_follow_up_questions=["Provide exact Q3 NDR."],
    )
    mock_llm = _MockResearchLLM(memo=fabricated_llm_memo)

    node_result = graph._thesis_synthesis_node(
        {
            "ticker": "LIVE",
            "thesis_text": "",
            "financials": _sample_financials(),
            "transcript_analysis": _sample_transcript_analysis(),
            "source_filings": [],
            "audit_trail": [],
            "errors": [],
        },
        llm=mock_llm,
    )

    assert "errors" not in node_result
    assert node_result["thesis_text"] == ""
    memo = node_result["final_memo"]
    assert memo is not None
    assert memo.overall_thesis_status == "UNSPECIFIED"
    assert memo.pillar_verdicts == []
    assert memo.executive_summary
    assert len(memo.key_financial_takeaways) == 5
    assert "QUARTERLY TAKEAWAY MODE" in mock_llm.memo_inputs[0]


def test_oversized_transcript_condensing_and_token_limit_retry() -> None:
    # 1. Condenser keeps header + Q&A tail within budget on 60k-char Alpha Vantage-style transcripts
    header = "# AAPL - 2026Q4 Earnings Call Transcript"
    prep_turns = "\n\n".join(f"**CEO:** Prepared remark paragraph {i} " + ("word " * 40) for i in range(120))
    qa_turns = "\n\n".join(f"**Analyst:** Q&A exchange {i} " + ("detail " * 40) for i in range(120))
    long_transcript = f"{header}\n\n{prep_turns}\n\n{qa_turns}"
    assert len(long_transcript) > 55_000

    condensed = graph._prepare_transcript_for_analysis(long_transcript, max_chars=36_000)
    assert len(condensed) <= 36_000
    assert header in condensed
    assert "Q&A exchange 119" in condensed

    # 2. _transcript_analysis_node retries cleanly on token/length limit errors
    sample_ta = _sample_transcript_analysis()

    class _TokenLimitRetryLLM:
        def __init__(self) -> None:
            self.transcript_attempts: list[int] = []

        def with_structured_output(self, schema: type[BaseModel], **_kwargs: Any) -> Any:
            parent = self
            assert schema is TranscriptAnalysis

            class _Runner:
                def invoke(self, messages: list[Any]) -> BaseModel:
                    prompt_len = sum(len(str(m.content)) for m in messages)
                    parent.transcript_attempts.append(prompt_len)
                    if len(parent.transcript_attempts) == 1:
                        raise RuntimeError(
                            "Could not parse response content as the length limit was reached"
                        )
                    return sample_ta

            return _Runner()

    mock_llm = _TokenLimitRetryLLM()
    node_result = graph._transcript_analysis_node(
        {"ticker": "AAPL", "transcript_text": long_transcript},
        llm=mock_llm,
    )

    assert "errors" not in node_result
    assert len(mock_llm.transcript_attempts) == 2
    assert mock_llm.transcript_attempts[1] < mock_llm.transcript_attempts[0]
    assert node_result["transcript_analysis"] is not None
    assert node_result["transcript_metadata"] is not None
    assert node_result["transcript_metadata"].quarter == "2026Q4"


def test_ytd_vs_3m_margin_calculations() -> None:
    """YTD cash flow margins never divide YTD FCF by 3M quarterly revenue."""
    financials = NormalizedFinancials(
        ticker="AAPL",
        period="Q3 2026",
        gaap_operating_income=35695.0,
        house_adjusted_ebit=35695.0,
        house_free_cash_flow=99674.0,
        adjustments=[
            AdjustmentLineItem(
                item_name="Stock-based compensation (3M Q3)",
                amount_millions=3401.0,
                treatment="DEDUCTED_AS_REAL_COST",
                rationale="Real economic compensation expense already expensed in GAAP EBIT.",
                filing_citation="10-Q Note 8",
            ),
        ],
        accounting_red_flags=[],
        extra_metrics={
            "revenue_millions": 109417.0,
            "cash_flow_period_basis": "9M_YTD",
            "sbc_millions": 10523.0,
            "house_fcf_margin_pct": 91.1,
        },
    )

    metrics_without_ytd_rev = compute_derived_metrics(financials)
    assert metrics_without_ytd_rev["gaap_operating_margin_pct"] == 32.62
    assert metrics_without_ytd_rev["house_adjusted_ebit_margin_pct"] == 32.62
    assert metrics_without_ytd_rev["sbc_pct_of_revenue"] == 3.11
    assert "house_fcf_margin_pct" not in metrics_without_ytd_rev

    metrics_with_ytd_rev = compute_derived_metrics(
        financials,
        context_metrics={"revenue_ytd_millions": 353810.0},
    )
    assert metrics_with_ytd_rev["gaap_operating_margin_pct"] == 32.62
    assert metrics_with_ytd_rev["house_adjusted_ebit_margin_pct"] == 32.62
    assert metrics_with_ytd_rev["sbc_pct_of_revenue"] == 3.11
    assert metrics_with_ytd_rev["house_fcf_margin_pct"] == 28.17

    updated, _ = apply_financial_overrides(
        financials,
        overrides={
            "cash_flow_period_basis": "9M_YTD",
            "ocf_millions": 116996.0,
            "capex_millions": -6799.0,
            "sbc_ytd_millions": 10523.0,
            "revenue_ytd_millions": 353810.0,
        },
    )
    assert updated.house_free_cash_flow == 99674.0
    assert updated.extra_metrics["house_fcf_margin_pct"] == 28.17
    assert updated.extra_metrics["sbc_pct_of_revenue"] == 3.11


def test_reasoning_effort_defaults_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Per-stage reasoning effort defaults cleanly and honors env overrides."""
    monkeypatch.setattr(llm_client, "load_dotenv", lambda: None)
    for var in (
        "LLM_REASONING_EFFORT",
        "LLM_FINANCIAL_REASONING_EFFORT",
        "LLM_TRANSCRIPT_REASONING_EFFORT",
        "LLM_SYNTHESIS_REASONING_EFFORT",
        "OPENAI_API_KEY",
        "OPENROUTER_BASE_URL",
        "LLM_MAX_TOKENS",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")

    fin_llm = llm_client._get_llm(stage="financial")
    tr_llm = llm_client._get_llm(stage="transcript")
    syn_llm = llm_client._get_llm(stage="synthesis")

    assert fin_llm.extra_body == {"reasoning": {"effort": "low"}}
    assert tr_llm.extra_body == {"reasoning": {"effort": "low"}}
    assert syn_llm.extra_body == {"reasoning": {"effort": "medium"}}

    monkeypatch.setenv("LLM_REASONING_EFFORT", "minimal")
    monkeypatch.setenv("LLM_SYNTHESIS_REASONING_EFFORT", "high")
    assert llm_client._get_llm(stage="financial").extra_body == {"reasoning": {"effort": "minimal"}}
    assert llm_client._get_llm(stage="synthesis").extra_body == {"reasoning": {"effort": "high"}}

    monkeypatch.setenv("LLM_FINANCIAL_REASONING_EFFORT", "default")
    assert llm_client._get_llm(stage="financial").extra_body is None

    monkeypatch.setenv("LLM_FINANCIAL_REASONING_EFFORT", "bogus")
    with pytest.raises(ValueError, match="Invalid reasoning effort"):
        llm_client.resolve_reasoning_effort("financial")

    # Non-OpenRouter endpoint uses top-level reasoning_effort instead of OpenRouter extra_body
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("LLM_FINANCIAL_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    openai_llm = llm_client._get_llm(stage="financial")
    assert openai_llm.extra_body is None
    assert openai_llm.reasoning_effort == "low"


def test_invoke_structured_retries_with_bumped_max_tokens_on_length_error() -> None:
    """Structured invocation retries with higher max_tokens when length limit triggers."""
    from langchain_core.messages import HumanMessage

    sample_fin = _sample_financials()
    observed_max_tokens: list[int] = []

    class _BumpingClient:
        def __init__(self, max_tokens: int = 8192, *, always_fail: bool = False) -> None:
            self.max_tokens = max_tokens
            self._always_fail = always_fail

        def model_copy(self, *, update: dict[str, Any]) -> _BumpingClient:
            return _BumpingClient(
                max_tokens=update["max_tokens"],
                always_fail=self._always_fail,
            )

        def with_structured_output(self, schema: type[BaseModel], **_kwargs: Any) -> Any:
            parent = self

            class _Runner:
                def invoke(self, _messages: list[Any]) -> BaseModel:
                    observed_max_tokens.append(parent.max_tokens)
                    if parent._always_fail or parent.max_tokens < 13_000:
                        raise RuntimeError(
                            "Could not parse response content as the length limit was reached"
                        )
                    return sample_fin

            return _Runner()

    result = llm_client._invoke_structured(
        _BumpingClient(max_tokens=8192),
        NormalizedFinancials,
        [HumanMessage(content="Extract ACME")],
    )
    assert result == sample_fin
    assert observed_max_tokens == [8192, 13192]

    observed_max_tokens.clear()
    with pytest.raises(RuntimeError, match="length limit"):
        llm_client._invoke_structured(
            _BumpingClient(max_tokens=8192, always_fail=True),
            NormalizedFinancials,
            [HumanMessage(content="Extract ACME")],
        )
    assert observed_max_tokens == [8192, 13192, 18192]

    # Switching to fallback_llm resets token-bump retries for the fallback model.
    observed_max_tokens.clear()
    fallback_result = llm_client._invoke_structured(
        _BumpingClient(max_tokens=8192, always_fail=True),
        NormalizedFinancials,
        [HumanMessage(content="Extract ACME")],
        fallback_llm=_BumpingClient(max_tokens=8192, always_fail=False),
    )
    assert fallback_result == sample_fin
    assert observed_max_tokens == [8192, 13192, 18192, 8192, 13192]


def test_fallback_model_resolution_and_byok_failover(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Option B falls back to cheaper Gemini model when primary/BYOK fails."""
    monkeypatch.setattr(llm_client, "load_dotenv", lambda: None)
    for var in (
        "DEFAULT_MODEL",
        "FALLBACK_MODEL",
        "LLM_FALLBACK_MODEL",
        "OPENROUTER_BASE_URL",
        "OPENAI_API_KEY",
        "LLM_REASONING_EFFORT",
        "LLM_FINANCIAL_REASONING_EFFORT",
        "LLM_TRANSCRIPT_REASONING_EFFORT",
        "LLM_SYNTHESIS_REASONING_EFFORT",
        "LLM_FINANCIAL_MODEL",
        "LLM_TRANSCRIPT_MODEL",
        "LLM_FILING_DIFF_MODEL",
        "LLM_SYNTHESIS_MODEL",
        "LLM_FINANCIAL_FALLBACK_MODEL",
        "LLM_TRANSCRIPT_FALLBACK_MODEL",
        "LLM_FILING_DIFF_FALLBACK_MODEL",
        "LLM_SYNTHESIS_FALLBACK_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")

    primary_fin, fallback_fin = llm_client._resolve_llm_with_fallback(None, stage="financial")
    assert primary_fin.model_name == llm_client.DEFAULT_MODEL_NAME
    assert fallback_fin is not None
    assert fallback_fin.model_name == llm_client.DEFAULT_FALLBACK_MODEL_NAME
    assert fallback_fin.extra_body == {"reasoning": {"effort": "low"}}

    monkeypatch.setenv("FALLBACK_MODEL", "google/gemini-3-flash-preview")
    _, custom_fallback = llm_client._resolve_llm_with_fallback(None, stage="synthesis")
    assert custom_fallback is not None
    assert custom_fallback.model_name == "google/gemini-3-flash-preview"
    assert custom_fallback.extra_body == {"reasoning": {"effort": "medium"}}

    monkeypatch.setenv("FALLBACK_MODEL", "none")
    _, disabled_fallback = llm_client._resolve_llm_with_fallback(None, stage="financial")
    assert disabled_fallback is None

    monkeypatch.setenv("FALLBACK_MODEL", llm_client.DEFAULT_MODEL_NAME)
    _, same_model_fallback = llm_client._resolve_llm_with_fallback(None, stage="financial")
    assert same_model_fallback is None

    # End-to-end failover: primary raises BYOK 429 error; fallback completes cleanly
    sample_fin = _sample_financials()
    sample_ta = _sample_transcript_analysis()
    sample_diff = _sample_filing_diff()
    sample_memo = _sample_memo()

    class _FallbackClient:
        model_name = "google/gemini-2.5-flash"

        def with_structured_output(self, schema: type[BaseModel], **_kwargs: Any) -> Any:
            class _Runner:
                def invoke(self, _messages: list[Any]) -> BaseModel:
                    if schema is NormalizedFinancials:
                        return sample_fin
                    if schema is TranscriptAnalysis:
                        return sample_ta
                    if schema is FilingDiffAnalysis:
                        return sample_diff
                    if schema is InvestmentMemo:
                        return sample_memo
                    raise AssertionError(f"Unexpected schema {schema}")

            return _Runner()

    class _FailingPrimaryClient:
        model_name = "google/gemini-4-hydrogen"
        fallback_llm = _FallbackClient()

        def with_structured_output(self, _schema: type[BaseModel], **_kwargs: Any) -> Any:
            class _Runner:
                def invoke(self, _messages: list[Any]) -> BaseModel:
                    raise RuntimeError("429 BYOK rate limit exceeded; shared capacity disabled")

            return _Runner()

    caplog.set_level("WARNING", logger="research_agent.llm_client")
    state = run_research("ACME", llm=_FailingPrimaryClient())

    assert state["errors"] == []
    assert state["financials"] is not None
    assert state["transcript_analysis"] is not None
    assert state["final_memo"] is not None
    assert "falling back to 'google/gemini-2.5-flash'" in caplog.text


def test_per_stage_model_and_fallback_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage model env vars override DEFAULT_MODEL / FALLBACK_MODEL selectively per node."""
    monkeypatch.setattr(llm_client, "load_dotenv", lambda: None)
    for var in (
        "DEFAULT_MODEL",
        "FALLBACK_MODEL",
        "LLM_FALLBACK_MODEL",
        "OPENROUTER_BASE_URL",
        "OPENAI_API_KEY",
        "LLM_FINANCIAL_MODEL",
        "LLM_TRANSCRIPT_MODEL",
        "LLM_FILING_DIFF_MODEL",
        "LLM_SYNTHESIS_MODEL",
        "LLM_FINANCIAL_FALLBACK_MODEL",
        "LLM_TRANSCRIPT_FALLBACK_MODEL",
        "LLM_FILING_DIFF_FALLBACK_MODEL",
        "LLM_SYNTHESIS_FALLBACK_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    monkeypatch.setenv("DEFAULT_MODEL", "deepseek/deepseek-v4.1-flash-1017")
    monkeypatch.setenv("FALLBACK_MODEL", "google/gemini-2.5-flash")
    monkeypatch.setenv("LLM_SYNTHESIS_MODEL", "google/gemini-4-hydrogen")
    monkeypatch.setenv("LLM_FILING_DIFF_MODEL", "google/gemini-2.5-flash-lite")

    assert llm_client.resolve_model_name("financial") == "deepseek/deepseek-v4.1-flash-1017"
    assert llm_client.resolve_model_name("transcript") == "deepseek/deepseek-v4.1-flash-1017"
    assert llm_client.resolve_model_name("filing_diff") == "google/gemini-2.5-flash-lite"
    assert llm_client.resolve_model_name("synthesis") == "google/gemini-4-hydrogen"
    assert (
        llm_client.resolve_model_name("synthesis", model="explicit/override-model")
        == "explicit/override-model"
    )

    fin_primary, fin_fallback = llm_client._resolve_llm_with_fallback(None, stage="financial")
    assert fin_primary.model_name == "deepseek/deepseek-v4.1-flash-1017"
    assert fin_fallback is not None
    assert fin_fallback.model_name == "google/gemini-2.5-flash"

    syn_primary, syn_fallback = llm_client._resolve_llm_with_fallback(None, stage="synthesis")
    assert syn_primary.model_name == "google/gemini-4-hydrogen"
    assert syn_fallback is not None
    assert syn_fallback.model_name == "google/gemini-2.5-flash"

    # Stage fallback overrides global FALLBACK_MODEL and suppresses self-fallback.
    monkeypatch.setenv("LLM_SYNTHESIS_FALLBACK_MODEL", "google/gemini-4-hydrogen")
    _, suppressed = llm_client._resolve_llm_with_fallback(None, stage="synthesis")
    assert suppressed is None

    monkeypatch.setenv("LLM_SYNTHESIS_FALLBACK_MODEL", "anthropic/claude-sonnet-4")
    _, custom_stage_fb = llm_client._resolve_llm_with_fallback(None, stage="synthesis")
    assert custom_stage_fb is not None
    assert custom_stage_fb.model_name == "anthropic/claude-sonnet-4"


def test_stage_llm_model_and_reasoning_logged_to_cli_and_logger(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify node model + reasoning effort emit to CLI stdout when INFO logging is off and via INFO logger when enabled."""
    import logging

    monkeypatch.setattr(llm_client, "load_dotenv", lambda: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    monkeypatch.setenv("DEFAULT_MODEL", "deepseek/deepseek-v4.1-flash-1017")
    monkeypatch.setenv("LLM_SYNTHESIS_MODEL", "google/gemini-4-hydrogen")
    monkeypatch.setenv("LLM_SYNTHESIS_REASONING_EFFORT", "high")

    # 1. Simulate local CLI without INFO logging enabled -> prints directly to stdout
    ra_logger = logging.getLogger("research_agent")
    prior_level = ra_logger.level
    ra_logger.setLevel(logging.WARNING)
    try:
        llm_client._resolve_llm_with_fallback(None, stage="financial")
        llm_client._resolve_llm_with_fallback(None, stage="synthesis")
    finally:
        ra_logger.setLevel(prior_level)

    cli_out = capsys.readouterr().out
    assert (
        "[financial_analysis_node] LLM: model='deepseek/deepseek-v4.1-flash-1017', reasoning='low'"
        in cli_out
    )
    assert (
        "[thesis_synthesis_node] LLM: model='google/gemini-4-hydrogen', reasoning='high'"
        in cli_out
    )

    # 2. Simulate web_app / INFO logger enabled -> emits via logger.info without duplicate stdout print
    with caplog.at_level(logging.INFO, logger="research_agent.llm_client"):
        llm_client._resolve_llm_with_fallback(None, stage="transcript")

    dup_out = capsys.readouterr().out
    assert dup_out == ""
    assert (
        "[transcript_analysis_node] LLM: model='deepseek/deepseek-v4.1-flash-1017', reasoning='low'"
        in caplog.text
    )


def test_compute_financials_genuine_fcf_math_and_period_checks() -> None:
    """Verify unconditional FCF recomputation, sign warnings, and 3M-vs-YTD guards."""
    sbc_3m_adj = AdjustmentLineItem(
        item_name="Stock-based compensation (3M Q3)",
        amount_millions=340.0,
        treatment="DEDUCTED_AS_REAL_COST",
        rationale="SBC is a real economic cost.",
        filing_citation="10-Q Income Statement",
    )

    # 1. Valid CRWD-like 9M YTD metrics: exact FCF and margin, zero warnings
    valid_fin = NormalizedFinancials(
        ticker="CRWD",
        period="Q3 FY27",
        gaap_operating_income=-45.0,
        house_adjusted_ebit=-45.0,
        house_free_cash_flow=301.852,
        adjustments=[sbc_3m_adj],
        accounting_red_flags=[],
        extra_metrics={
            "ocf_millions": 1786.381,
            "capex_millions": -384.793,
            "capitalized_software_millions": -75.024,
            "sbc_millions": 1024.712,
            "revenue_millions": 1583.419,
            "revenue_ytd_millions": 4439.945,
            "cash_flow_period_basis": "9M_YTD",
        },
    )
    updated, audit = apply_financial_overrides(valid_fin)
    assert audit == []
    assert updated.house_free_cash_flow == 301.852
    assert updated.extra_metrics["house_fcf_margin_pct"] == 6.8

    # 2. Miscalculated LLM house_free_cash_flow is corrected even when overrides=None
    wrong_fcf_fin = valid_fin.model_copy(update={"house_free_cash_flow": 999.0})
    updated_wrong, audit_wrong = apply_financial_overrides(wrong_fcf_fin)
    assert updated_wrong.house_free_cash_flow == 301.852
    assert any("Recomputed house_free_cash_flow" in entry for entry in audit_wrong)

    # 3. Positive capex_millions / capitalized_software_millions emit sign warnings
    pos_cf_fin = valid_fin.model_copy(
        update={
            "extra_metrics": {
                **valid_fin.extra_metrics,
                "capex_millions": 384.793,
                "capitalized_software_millions": 75.024,
            }
        }
    )
    _, audit_pos = apply_financial_overrides(pos_cf_fin)
    assert any("Math check warning: capex_millions is positive" in e for e in audit_pos)
    assert any(
        "Math check warning: capitalized_software_millions is positive" in e
        for e in audit_pos
    )

    # 4. 3M-vs-YTD SBC mixing emits a math check warning
    mixed_sbc_fin = valid_fin.model_copy(
        update={
            "extra_metrics": {
                **valid_fin.extra_metrics,
                "sbc_millions": 340.0,
            }
        }
    )
    _, audit_mixed = apply_financial_overrides(mixed_sbc_fin)
    assert any(
        "Math check warning: cash_flow_period_basis is 9M_YTD" in e
        and "equals 3M Income Statement SBC" in e
        for e in audit_mixed
    )

    # 5. Missing YTD SBC avoids falling back to 3M adjustment SBC and logs a note
    missing_sbc_metrics = {
        k: v for k, v in valid_fin.extra_metrics.items() if k != "sbc_millions"
    }
    missing_sbc_fin = valid_fin.model_copy(
        update={
            "house_free_cash_flow": 500.0,
            "extra_metrics": missing_sbc_metrics,
        }
    )
    updated_missing, audit_missing = apply_financial_overrides(missing_sbc_fin)
    assert updated_missing.house_free_cash_flow == 500.0
    assert any("Math check note:" in e for e in audit_missing)


def test_filing_diff_fixtures_node_execution_and_balanced_synthesis() -> None:
    """Verify ACME/WIDG sample diff fixtures, node skip/retry/error paths, and synthesis rules."""
    acme_diff = fetch_filing_diff.invoke({"ticker": "ACME"})
    widg_diff = fetch_filing_diff.invoke({"ticker": "WIDG"})
    assert "Net Dollar Retention (NDR)" in acme_diff
    assert "net-90 and net-120 payment structures" in acme_diff
    assert "patent infringement" in acme_diff
    assert "ASU 2023-09" in widg_diff
    assert "Remaining Performance Obligations" in widg_diff
    assert "workforce reductions extending through mid-2027" in widg_diff
    assert read_optional_filing_diff("NONEXISTENT_TICKER") == ""

    # 1. Empty diff skips LLM cleanly (and still records compared_filings in audit_trail when provided)
    skipped = graph._filing_diff_node({"ticker": "EMPTY", "filing_diff_text": ""})
    assert skipped == {"filing_diff_analysis": None}

    from research_agent.schemas import FilingAuditRecord

    prior_rec = FilingAuditRecord(
        form="10-Q",
        filing_date="2026-07-31",
        period_of_report="2026-06-30",
        accession_number="0001-26-000002",
        description="Prior periodic filing compared for redline diffs",
    )
    skipped_with_prior = graph._filing_diff_node(
        {"ticker": "EMPTY", "filing_diff_text": "", "compared_filings": [prior_rec]}
    )
    assert skipped_with_prior["filing_diff_analysis"] is None
    assert len(skipped_with_prior["audit_trail"]) == 1
    assert "0001-26-000002" in skipped_with_prior["audit_trail"][0]
    assert "No material redline changes detected" in skipped_with_prior["audit_trail"][0]

    # 2. Oversized diff condenses and retries on token-limit error
    huge_diff = "# TEST — Redline\n" + ("\n".join(f"- Line {i} material change" for i in range(4000)))
    sample_diff = _sample_filing_diff()

    class _DiffRetryLLM:
        def __init__(self) -> None:
            self.prompt_lengths: list[int] = []

        def with_structured_output(self, schema: type[BaseModel], **_kwargs: Any) -> Any:
            parent = self
            assert schema is FilingDiffAnalysis

            class _Runner:
                def invoke(self, messages: list[Any]) -> BaseModel:
                    parent.prompt_lengths.append(sum(len(str(m.content)) for m in messages))
                    if len(parent.prompt_lengths) == 1:
                        raise RuntimeError("Response hit length limit")
                    return sample_diff

            return _Runner()

    retry_llm = _DiffRetryLLM()
    retry_res = graph._filing_diff_node(
        {"ticker": "ACME", "filing_diff_text": huge_diff},
        llm=retry_llm,
    )
    assert "errors" not in retry_res
    assert len(retry_llm.prompt_lengths) == 2
    assert retry_llm.prompt_lengths[1] < retry_llm.prompt_lengths[0]
    assert retry_res["filing_diff_analysis"] == sample_diff

    # 3. Failing LLM isolates error cleanly
    class _FailingDiffLLM:
        def with_structured_output(self, _schema: type[BaseModel], **_kwargs: Any) -> Any:
            class _Runner:
                def invoke(self, _messages: list[Any]) -> BaseModel:
                    raise RuntimeError("Diff endpoint down")

            return _Runner()

    err_res = graph._filing_diff_node(
        {"ticker": "ACME", "filing_diff_text": acme_diff},
        llm=_FailingDiffLLM(),
    )
    assert err_res["filing_diff_analysis"] is None
    assert "filing_diff_node failed for 'ACME'" in err_res["errors"][0]

    # 4. Synthesis prompt incorporates FilingDiffAnalysis and balanced non-downgrade guidance
    benign_diff = FilingDiffAnalysis(
        ticker="WIDG",
        current_filing="10-Q (Period 2026-09-30)",
        compared_filings=["10-Q (Period 2026-06-30)"],
        overall_diff_risk="LOW",
        signals=[
            FilingDiffSignal(
                section="Note 2 — Accounting Pronouncements",
                change_type="BENIGN_OR_PROCEDURAL",
                severity="INFORMATIONAL",
                comparison_basis="Q3 2026 10-Q vs. Q2 2026 10-Q",
                current_excerpt="Adopted ASU 2023-09 with no financial impact.",
                analytical_implication="Neutral compliance roll-forward; no thesis impact.",
            )
        ],
        summary="Routine compliance update only.",
    )
    messages = graph._build_synthesis_messages(
        ticker="WIDG",
        thesis_text="Pillar 1: NDR >= 115%.",
        financials=_sample_financials(),
        transcript_analysis=None,
        filing_diff_analysis=benign_diff,
        upstream_errors=[],
        source_filings=[],
        transcript_metadata=None,
        period_warnings=[],
    )
    sys_content = str(messages[0].content)
    human_content = str(messages[1].content)
    assert "do NOT downgrade a pillar" in sys_content
    assert "### FilingDiffAnalysis" in human_content
    assert "Adopted ASU 2023-09" in human_content





