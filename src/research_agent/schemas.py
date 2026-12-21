"""Strict Pydantic v2 data contracts and LangGraph state schema."""

from __future__ import annotations

import operator
from collections.abc import Sequence
from typing import Annotated, Any, Literal, NotRequired, TypedDict

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_MODEL_NAME = "google/gemini-4-hydrogen"


class ResearchCancelledError(Exception):
    """Raised when an active research run is aborted by user request."""


ThesisStatus = Literal["INTACT", "AT-RISK", "BROKEN"]
OverallThesisStatus = Literal["INTACT", "AT-RISK", "BROKEN", "UNSPECIFIED"]


def derive_overall_thesis_status(
    pillar_verdicts: Sequence[ThesisPillarVerdict],
) -> OverallThesisStatus:
    """Deterministically roll up ``overall_thesis_status`` from pillar verdicts.

    - ``UNSPECIFIED`` when ``pillar_verdicts`` is empty (Quarterly Takeaway Mode).
    - ``BROKEN`` if any pillar is ``BROKEN``.
    - ``AT-RISK`` if no pillar is ``BROKEN`` and at least one is ``AT-RISK``.
    - ``INTACT`` only when all pillars are ``INTACT``.
    """
    if not pillar_verdicts:
        return "UNSPECIFIED"
    statuses = {verdict.status for verdict in pillar_verdicts}
    if "BROKEN" in statuses:
        return "BROKEN"
    if "AT-RISK" in statuses:
        return "AT-RISK"
    return "INTACT"


class AdjustmentLineItem(BaseModel):
    """Single non-GAAP reconciliation line item evaluated under house accounting rules."""

    model_config = ConfigDict(extra="forbid")

    item_name: str = Field(
        ...,
        description="Name of the non-GAAP adjustment line item (e.g., 'Stock-based compensation').",
    )
    amount_millions: float = Field(
        ...,
        description=(
            "Signed pre-tax EBIT bridge impact in $M ('+' for expenses management adds "
            "back to boost Non-GAAP EBIT, '-' for gains or expense reversals/credits)."
        ),
    )
    treatment: Literal["ADDED_BACK", "DEDUCTED_AS_REAL_COST", "EXCLUDED"] = Field(
        ...,
        description=(
            "House accounting treatment applied to this line item: "
            "'ADDED_BACK' for valid non-recurring items added to GAAP EBIT, "
            "'DEDUCTED_AS_REAL_COST' for real economic expenses like SBC ($0 EBIT bridge impact), or "
            "'EXCLUDED' when disallowed from add-backs ($0 EBIT bridge impact)."
        ),
    )
    rationale: str = Field(
        ...,
        description="Institutional justification for the chosen accounting treatment.",
    )
    filing_citation: str = Field(
        ...,
        description="Exact filing section, table, or footnote citation supporting the figure.",
    )


class NormalizedFinancials(BaseModel):
    """Normalized institutional financial summary derived from SEC filings."""

    model_config = ConfigDict(extra="forbid")

    ticker: str = Field(..., description="Equity ticker symbol (e.g., 'ACME').")
    period: str = Field(..., description="Reporting period covered by the filing (e.g., 'Q3 2026').")
    gaap_operating_income: float = Field(
        ...,
        description="Reported GAAP operating income (EBIT) in $M ('+' profit, '-' loss).",
    )
    house_adjusted_ebit: float = Field(
        ...,
        description=(
            "House-normalized EBIT in $M computed deterministically from gaap_operating_income "
            "plus signed ADDED_BACK adjustments (DEDUCTED_AS_REAL_COST and EXCLUDED items "
            "contribute $0 bridge impact)."
        ),
    )
    house_free_cash_flow: float = Field(
        ...,
        description=(
            "House-normalized Free Cash Flow in $M under GAAP Cash Flow Statement sign "
            "conventions: operating_cash_flow + capex + capitalized_software - sbc, where "
            "operating_cash_flow is signed ('+' inflow, '-' outflow), capex and "
            "capitalized_software are signed investing cash flows ('-' outflows, '+' rare "
            "net disposal/reimbursement inflows), and sbc is the signed GAAP OCF non-cash "
            "reconciliation line ('+' expense added back in OCF, '-' rare net forfeiture reversals)."
        ),
    )
    adjustments: list[AdjustmentLineItem] = Field(
        ...,
        description="Itemized reconciliation of management non-GAAP adjustments under house rules.",
    )
    accounting_red_flags: list[str] = Field(
        ...,
        description="Identified accounting, working-capital, or disclosure red flags.",
    )
    extra_metrics: dict[str, float | str] = Field(
        default_factory=dict,
        description=(
            "Additional filing-specific numeric KPIs and period metadata such as DSO, RPO, "
            "deferred revenue, revenue_millions (3M quarterly), revenue_ytd_millions (6M/9M "
            "YTD when cash flows are YTD), cash_flow_period_basis ('3M', '6M_YTD', "
            "'9M_YTD'), and signed GAAP Cash Flow Statement inputs (ocf_millions, "
            "capex_millions negative for outflows, capitalized_software_millions negative for "
            "outflows, sbc_millions positive for OCF add-back or negative for forfeiture reversals)."
        ),
    )


class TranscriptSignal(BaseModel):
    """Specific qualitative or quantitative signal extracted from an earnings call transcript."""

    model_config = ConfigDict(extra="forbid")

    topic: str = Field(..., description="Subject area of the commentary (e.g., 'Net Dollar Retention').")
    signal_type: Literal[
        "BULLISH_CONFIRMATION",
        "HEDGING_LANGUAGE",
        "EVASIVE_QA",
        "GUIDANCE_CAVEAT",
        "WITHDRAWN_METRIC",
    ] = Field(
        ...,
        description=(
            "Classification of management's communication pattern: "
            "'BULLISH_CONFIRMATION' for specific quantitative or operational wins backed by KPIs, "
            "'HEDGING_LANGUAGE' for qualitative caveats or softened phrasing replacing hard metrics, "
            "'EVASIVE_QA' for dodged, pivoted, or partially answered analyst questions, "
            "'GUIDANCE_CAVEAT' for conditional, wide, or macro-hedged forward outlook framing, or "
            "'WITHDRAWN_METRIC' when management discontinues or reduces the reporting frequency of a "
            "previously disclosed metric."
        ),
    )
    quote: str = Field(..., description="Verbatim excerpt from the earnings transcript.")
    speaker: str = Field(..., description="Name and/or title of the speaker (e.g., 'CFO').")
    analytical_implication: str = Field(
        ...,
        description="Interpretation of what this signal implies for business fundamentals or thesis risk.",
    )


class TranscriptAuditRecord(BaseModel):
    """Provenance record for the earnings call transcript evaluated during research."""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(
        ...,
        description=(
            "Transcript origin/provider (e.g., 'fixture', 'local_file', "
            "'uploaded', 'inline', 'alpha_vantage')."
        ),
    )
    quarter: str | None = Field(
        default=None,
        description="Fiscal quarter of the earnings call (e.g., '2026Q4', 'Q3 2026'), if known.",
    )
    transcript_date: str | None = Field(
        default=None,
        description="Date of the earnings call in ISO YYYY-MM-DD format, if known.",
    )
    reference: str | None = Field(
        default=None,
        description="File path, uploaded filename, or provider identifier for the transcript.",
    )


class TranscriptAnalysis(BaseModel):
    """Structured analysis of management tone and Q&A credibility in an earnings call."""

    model_config = ConfigDict(extra="forbid")

    ticker: str = Field(..., description="Equity ticker symbol.")
    transcript_quarter: str | None = Field(
        default=None,
        description="Fiscal quarter of the analyzed earnings call, if known.",
    )
    transcript_date: str | None = Field(
        default=None,
        description="Date of the analyzed earnings call (ISO YYYY-MM-DD), if known.",
    )
    overall_tone_shift: Literal["IMPROVING", "STABLE", "DETERIORATING"] = Field(
        ...,
        description="Direction of management tone comparing prepared remarks, Q&A, and prior expectations.",
    )
    signals: list[TranscriptSignal] = Field(
        ...,
        description="Evidence-backed communication signals identified in the transcript.",
    )
    unanswered_analyst_questions: list[str] = Field(
        ...,
        description="Specific analyst questions that management deflected, pivoted away from, or left unanswered.",
    )


class FilingDiffSignal(BaseModel):
    """Material textual change or disclosure addition/removal detected across SEC filings."""

    model_config = ConfigDict(extra="forbid")

    section: str = Field(
        ...,
        description=(
            "Filing section or footnote containing the change (e.g., 'Part II, Item 1A — "
            "Risk Factors', 'Part I, Item 2 — MD&A', or 'Note 3 — Revenue Recognition')."
        ),
    )
    change_type: Literal[
        "NEW_RISK_FACTOR",
        "NEW_FOOTNOTE",
        "ACCOUNTING_POLICY_CHANGE",
        "DEMAND_LIQUIDITY_SHIFT",
        "CONTINGENCY_LITIGATION",
        "STEALTH_KPI_REMOVAL",
        "BENIGN_OR_PROCEDURAL",
    ] = Field(
        ...,
        description=(
            "Classification of the SEC filing change: "
            "'NEW_RISK_FACTOR' for newly added or materially expanded risk factor language, "
            "'NEW_FOOTNOTE' for a newly introduced accounting or disclosure footnote, "
            "'ACCOUNTING_POLICY_CHANGE' for edits to revenue recognition, critical estimates, or capitalization policies, "
            "'DEMAND_LIQUIDITY_SHIFT' for softened demand, RPO/backlog, margin, or liquidity phrasing in MD&A, "
            "'CONTINGENCY_LITIGATION' for new or escalated legal, regulatory, or loss-contingency disclosures, "
            "'STEALTH_KPI_REMOVAL' for quiet omission or redefinition of a previously reported KPI, or "
            "'BENIGN_OR_PROCEDURAL' for routine date roll-forwards, ASU adoptions, or neutral clarifications."
        ),
    )
    severity: Literal["HIGH", "MEDIUM", "LOW", "INFORMATIONAL"] = Field(
        ...,
        description="Materiality assessment of the change for fundamental credit/equity risk.",
    )
    comparison_basis: str = Field(
        ...,
        description="Exact filings compared for this section (e.g., 'Q3 2026 10-Q vs. Q2 2026 10-Q').",
    )
    prior_excerpt: str | None = Field(
        default=None,
        description="Relevant excerpt from the prior filing for modified or removed prose; null if newly added.",
    )
    current_excerpt: str = Field(
        ...,
        description="Relevant excerpt from the current filing (or description of removed text).",
    )
    analytical_implication: str = Field(
        ...,
        description=(
            "Objective interpretation of what the textual edit signals for fundamentals, "
            "accounting quality, or investment thesis risk (note explicitly if neutral/benign)."
        ),
    )


class FilingDiffAnalysis(BaseModel):
    """Structured analysis of deterministic redline diffs across sequential SEC periodic filings."""

    model_config = ConfigDict(extra="forbid")

    ticker: str = Field(..., description="Equity ticker symbol.")
    current_filing: str = Field(
        ...,
        description="Current periodic filing evaluated (form, period of report, and filing date).",
    )
    compared_filings: list[str] = Field(
        default_factory=list,
        description="Prior periodic filings (10-Q and/or 10-K) compared against the current filing.",
    )
    overall_diff_risk: Literal["ELEVATED", "MODERATE", "LOW", "NONE"] = Field(
        ...,
        description="Aggregate risk assessment across all detected redline changes.",
    )
    signals: list[FilingDiffSignal] = Field(
        default_factory=list,
        description="Evidence-backed material changes identified across the filing redlines.",
    )
    summary: str = Field(
        ...,
        description="Concise summary of the most consequential filing changes or confirmation that diffs are routine.",
    )


class ThesisPillarVerdict(BaseModel):
    """Adversarial pressure-test verdict for a single investment thesis pillar."""

    model_config = ConfigDict(extra="forbid")

    pillar_name: str = Field(..., description="Concise title of the investment thesis pillar.")
    original_assumption: str = Field(
        ...,
        description="Core falsifiable assumption underlying this thesis pillar.",
    )
    status: ThesisStatus = Field(
        ...,
        description=(
            "INTACT: assumption holds with no break triggers met. "
            "AT-RISK: early negative trends or disclosure opacity, but hard quantitative "
            "break thresholds are not yet breached. "
            "BROKEN: an explicit quantitative or qualitative break trigger is directly breached."
        ),
    )
    supporting_evidence: list[str] = Field(
        ...,
        description="Primary-source evidence confirming or supporting the pillar.",
    )
    disconfirming_evidence: list[str] = Field(
        ...,
        description="Primary-source evidence contradicting or weakening the pillar.",
    )
    citations: list[str] = Field(
        ...,
        description="Exact citations to filing footnotes, tables, and transcript exchanges.",
    )


class FilingAuditRecord(BaseModel):
    """Provenance record for a single SEC filing ingested during research."""

    model_config = ConfigDict(extra="forbid")

    form: str = Field(..., description="SEC form type (e.g., '10-Q', '8-K', '10-K').")
    filing_date: str = Field(..., description="ISO YYYY-MM-DD date filed with the SEC.")
    period_of_report: str | None = Field(
        default=None,
        description="Reporting period end date (ISO YYYY-MM-DD), if present.",
    )
    accession_number: str = Field(..., description="SEC EDGAR accession number.")
    items: list[str] = Field(
        default_factory=list,
        description="Form item numbers covered by the filing (e.g., ['2.02', '9.01']).",
    )
    description: str | None = Field(
        default=None,
        description="Human-readable role of the filing in the research packet.",
    )
    sec_url: str | None = Field(
        default=None,
        description="SEC EDGAR filing homepage or document URL, if available.",
    )


class InvestmentMemo(BaseModel):
    """Final synthesized institutional research memo pressure-testing the investment thesis."""

    model_config = ConfigDict(extra="forbid")

    ticker: str = Field(..., description="Equity ticker symbol.")
    executive_summary: str = Field(
        ...,
        description="Concise investment committee summary of findings and thesis durability.",
    )
    overall_thesis_status: OverallThesisStatus = Field(
        ...,
        description=(
            "Aggregate verdict across all thesis pillars using deterministic roll-up: "
            "'BROKEN' if any pillar is BROKEN, 'AT-RISK' if no pillar is BROKEN and at "
            "least one is AT-RISK, 'INTACT' only when all pillars are INTACT, or "
            "'UNSPECIFIED' when no thesis_text is supplied (Quarterly Takeaway Mode)."
        ),
    )
    pillar_verdicts: list[ThesisPillarVerdict] = Field(
        default_factory=list,
        description=(
            "Individual pressure-test verdicts for each thesis pillar (empty list [] "
            "when no thesis_text is supplied)."
        ),
    )
    key_financial_takeaways: list[str] = Field(
        ...,
        description="Key takeaways from house-normalized financial and working-capital analysis.",
    )
    recommended_follow_up_questions: list[str] = Field(
        ...,
        description="Targeted diligence questions for management or follow-up primary research.",
    )
    source_filings: list[FilingAuditRecord] = Field(
        default_factory=list,
        description="Structured SEC EDGAR provenance records for all filings consumed in this memo.",
    )
    compared_filings: list[FilingAuditRecord] = Field(
        default_factory=list,
        description=(
            "Structured SEC EDGAR provenance records for prior-period 10-Q/10-K filings "
            "compared during redline diffing."
        ),
    )
    transcript_metadata: TranscriptAuditRecord | None = Field(
        default=None,
        description=(
            "Structured provenance record (source, fiscal quarter, and/or call date) "
            "for the evaluated earnings call transcript, if one was analyzed."
        ),
    )

    @model_validator(mode="after")
    def _enforce_overall_thesis_rollup(self) -> InvestmentMemo:
        """Enforce deterministic roll-up of ``overall_thesis_status`` from pillars."""
        self.overall_thesis_status = derive_overall_thesis_status(self.pillar_verdicts)
        return self


class ResearchState(TypedDict):
    """Shared LangGraph state with isolated keys for parallel research branches."""

    ticker: str
    thesis_text: str
    transcript_text: NotRequired[str]
    filing_diff_text: NotRequired[str]
    footnote_topics: NotRequired[list[str] | None]
    extra_footnote_keywords: NotRequired[dict[str, list[str]] | None]
    financial_overrides: NotRequired[dict[str, Any] | None]
    financials: NormalizedFinancials | None
    transcript_analysis: TranscriptAnalysis | None
    filing_diff_analysis: NotRequired[FilingDiffAnalysis | None]
    final_memo: InvestmentMemo | None
    source_filings: NotRequired[list[FilingAuditRecord]]
    compared_filings: NotRequired[list[FilingAuditRecord]]
    transcript_metadata: NotRequired[TranscriptAuditRecord | None]
    preloaded_edgar_packet: NotRequired[dict[str, Any] | None]
    halted_reason: NotRequired[str | None]
    audit_trail: NotRequired[Annotated[list[str], operator.add]]
    errors: Annotated[list[str], operator.add]
