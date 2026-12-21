---
name: filing-redlines
description: Audit deterministic paragraph-level diffs across sequential SEC 10-Q and 10-K filings to classify newly added risk factors, new footnotes, accounting-policy edits, MD&A tone shifts, contingencies, and stealth KPI removals.
---

# SEC Filing Redline Analysis Methodology

## Objective
Evaluate pre-computed deterministic paragraph diffs comparing the latest Form 10-Q or Form 10-K against prior periodic filings (prior 10-Q and/or prior 10-K) to produce a concise, evidence-backed `FilingDiffAnalysis`.

## Signal Classification Protocol

1. **New & Modified Risk Factors (`NEW_RISK_FACTOR`)**
   - On a **Form 10-Q**, evaluate newly added Item 1A risk factors (since issuers omit unchanged 10-K risks).
   - On a **Form 10-K**, inspect both brand-new risk factors and subtle word-level or clause-level edits to existing risk factors vs. the prior-year 10-K (e.g., shifting from *"could potentially occur"* to *"we have experienced..."*).

2. **New Footnotes (`NEW_FOOTNOTE`)**
   - Flag completely new footnotes introduced since the prior comparison filing (e.g., a new restructuring program, acquisition accounting, debt covenant modification, or variable interest entity note).

3. **Accounting Policy & Critical Estimate Tweaks (`ACCOUNTING_POLICY_CHANGE`)**
   - Inspect Significant Accounting Policies, Revenue Recognition (ASC 606), ASC 350-40 software capitalization, and Critical Accounting Estimates for changes to standalone selling price allocations, payment-term extensions, allowance methodologies, or useful-life assumptions.

4. **Demand, Margin & Liquidity Phrasing Shifts (`DEMAND_LIQUIDITY_SHIFT`)**
   - Flag softened MD&A language around customer demand, RPO/backlog conversion, gross margin headwinds, pricing concessions, cash burn, or debt-covenant headroom.

5. **Contingencies & Litigation Escalations (`CONTINGENCY_LITIGATION`)**
   - Flag newly disclosed lawsuits, regulatory investigations, expanded estimated loss ranges (*"reasonably possible"* to *"probable"*), or new indemnity/guarantee exposures.

6. **Stealth KPI & Disclosure Removals (`STEALTH_KPI_REMOVAL`)**
   - Flag tables, recurring quantitative KPIs (e.g., Net Dollar Retention, cohort metrics, subscriber additions), or segment splits that were silently omitted or redefined compared with the prior filing.

7. **Benign & Procedural Edits (`BENIGN_OR_PROCEDURAL`)**
   - Classify routine calendar roll-forwards, immaterial grammar cleanup, standard non-cash ASU effective-date disclosures, or expanded transparency (e.g., adding more granular RPO maturity buckets) accurately as `BENIGN_OR_PROCEDURAL` with `severity="INFORMATIONAL"` or `"LOW"`. Do **not** manufacture negative red flags out of neutral compliance updates.

## Output Discipline
- Cite exact `section` names and `comparison_basis` from the diff packet.
- Quote `prior_excerpt` (for modified/removed prose) and `current_excerpt` concisely, keeping outputs within token budgets.
- Set `overall_diff_risk` to `"NONE"` or `"LOW"` when diffs are purely procedural or neutral, reserving `"MODERATE"` and `"ELEVATED"` for concrete accounting, demand, legal, or disclosure deterioration.
