---
name: thesis-pressure-test
description: Pressure-test an existing investment thesis by decomposing it into falsifiable KPIs, hunting for disconfirming evidence across normalized financials and transcript signals, and grading each pillar with citations.
---

# Investment Thesis Pressure-Test Methodology

## Objective
Synthesize the normalized financial analysis (`NormalizedFinancials`), earnings call analysis (`TranscriptAnalysis`, if available), and SEC filing redline diff analysis (`FilingDiffAnalysis`, if available) to produce an objective, citation-backed `InvestmentMemo`. Operate in **Thesis Mode** when `thesis_text` is provided, or **Quarterly Takeaway Mode** when `thesis_text` is empty.

## Operating Modes

### Mode A: Thesis Mode (`thesis_text` provided)
1. **Decompose Thesis into Falsifiable Pillars**
   - Break the investment thesis into discrete, testable pillars with explicit quantitative assumptions (e.g., *"NDR >= 115%"*, *"True FCF margin > 20%"*, *"Gross margin expansion via pricing power"*).
   - Preserve each pillar's `original_assumption` verbatim or accurately summarized so goalposts are never shifted.

2. **Hunt Actively for Disconfirming Evidence**
   - Adopt an adversarial investment-committee mindset: actively search `NormalizedFinancials`, `TranscriptAnalysis`, and `FilingDiffAnalysis` for data that falsifies or undermines each pillar.
   - Never accept management non-GAAP adjustments at face value when testing operating leverage or FCF pillars; evaluate against `house_adjusted_ebit`, `house_free_cash_flow`, and working-capital trends (`extra_metrics` and `accounting_red_flags`).
   - Pair quantitative deterioration (e.g., rising DSO, recurring restructuring, SBC drag) with qualitative signals (e.g., `EVASIVE_QA`, `WITHDRAWN_METRIC`, `HEDGING_LANGUAGE` on NDR, subscriber/unit KPIs, or pricing) and filing redlines (`STEALTH_KPI_REMOVAL`, `ACCOUNTING_POLICY_CHANGE`, `DEMAND_LIQUIDITY_SHIFT`, `CONTINGENCY_LITIGATION`, `NEW_RISK_FACTOR`).
   - **Balanced Filing-Diff Grading Rule:** Do **not** downgrade a thesis pillar to `AT-RISK` or `BROKEN` solely because an SEC filing contains new disclosures or textual edits. Routine compliance updates (`BENIGN_OR_PROCEDURAL`), expanded transparency, or unrelated risk additions must not penalize an unrelated pillar—only downgrade when a filing change carries a direct negative fundamental, accounting-quality, or break-trigger implication for that specific pillar.

3. **Grade Each Pillar Rigorously**
   - `INTACT`: Primary-source quantitative KPIs and management commentary confirm the original assumption with no material contradictions or break triggers met.
   - `AT-RISK`: Leading indicators, early negative margin/working-capital trends, or disclosure opacity show meaningful drift toward a break trigger, but hard quantitative break thresholds are not yet breached.
   - `BROKEN`: Normalized financials or transcript disclosures directly breach an explicit quantitative or qualitative break trigger.

4. **Strict Citation & Roll-Up**
   - Every `ThesisPillarVerdict` must list both `supporting_evidence` and `disconfirming_evidence`, backed by primary-source `citations` (filing footnotes, financial tables, filing redlines with comparison basis, and transcript speaker quotes).
   - Set `overall_thesis_status` (`INTACT`, `AT-RISK`, or `BROKEN`) using the deterministic roll-up rule: `BROKEN` if any pillar is `BROKEN`, `AT-RISK` if no pillar is `BROKEN` and at least one is `AT-RISK`, and `INTACT` only when all pillars are `INTACT`.
   - Conclude with concrete `recommended_follow_up_questions` targeting unresolved gaps and `unanswered_analyst_questions`.

### Mode B: Quarterly Takeaway Mode (`thesis_text` empty)
1. **Do Not Fabricate Thesis Pillars**
   - Set `pillar_verdicts = []` and `overall_thesis_status = "UNSPECIFIED"`.
   - **Never** invent, infer, or synthesize hypothetical investment thesis pillars when no `thesis_text` was supplied.

2. **Deliver a Citation-Backed Earnings Quality & Key Takeaways Memo**
   - Use `executive_summary` to summarize overall quarterly earnings quality, cash conversion, and management credibility.
   - Populate `key_financial_takeaways` with **5–7 concrete, citation-backed bullets** covering:
     - GAAP vs. House EBIT and Free Cash Flow bridges (`house_adjusted_ebit`, `house_free_cash_flow`, and cash flow period basis such as `3M` vs. `9M_YTD`),
     - ASC 350-40 capitalized software, SBC intensity (% of revenue), and restructuring recurrence impacts,
     - Gross margin trajectory, RPO/deferred revenue momentum, and working-capital trends (DSO, AR vs. revenue growth, unbilled receivables), and
     - Earnings call tone, guidance caveats, withdrawn/less-frequent metrics (`WITHDRAWN_METRIC`), and evasive Q&A signals (when `TranscriptAnalysis` is present), plus
     - Material SEC filing redline changes (new/changed risk factors, accounting policy tweaks, stealth KPI removals, or litigation/contingency updates when `FilingDiffAnalysis` is present).
     - **Cash Flow Period & Math Reconciliation Rules:**
       - When `extra_metrics["cash_flow_period_basis"]` is `"6M_YTD"`, `"9M_YTD"`, or `"12M_YTD"`, `house_free_cash_flow` and `house_fcf_margin_pct` reflect cumulative YTD figures (`YTD OCF + YTD CapEx + YTD Capitalized Software - YTD SBC`, divided by `revenue_ytd_millions`), whereas `gaap_operating_income`, `house_adjusted_ebit`, and quarterly 8-K headline FCF/OCF figures are 3-month standalone and exclude SBC.
       - **Never** treat a YTD `house_free_cash_flow` that is lower than a 3-month management Non-GAAP FCF headline as a calculation error or unreconciled period mismatch when `cash_flow_period_basis` is YTD and YTD SBC was deducted—explicitly note both the YTD period basis and the YTD SBC deduction alongside the 3-month pre-SBC management figure.
       - **Do** highlight genuine math or period-mixing warnings surfaced in `[Audit]` flags or `Upstream Pipeline Errors` (such as deterministic `house_adjusted_ebit` or `house_free_cash_flow` recomputation deltas, suspected 3M-vs-YTD SBC mixing, missing `revenue_ytd_millions`, or positive CapEx/capitalized software sign anomalies).
   - Conclude with actionable `recommended_follow_up_questions` for ongoing primary diligence.
