---
name: non-gaap-adjustments
description: Normalize management non-GAAP financial metrics using strict institutional house accounting discipline, enforcing SBC deduction, restructuring recurrence tests, capitalized software exclusion, and exact footnote citations.
---

# Non-GAAP Financial Normalization Methodology

## Objective
Audit management-reported non-GAAP metrics (such as Adjusted EBITDA, Non-GAAP Operating Income, and Non-GAAP Free Cash Flow) against primary SEC filing tables and footnotes to produce `NormalizedFinancials`.

## Mandatory House Accounting Rules

1. **Stock-Based Compensation (SBC) Is a Real Economic Cost**
   - **NEVER** add back SBC when computing `house_adjusted_ebit` or `house_free_cash_flow`.
   - Record SBC as an `AdjustmentLineItem` with `treatment="DEDUCTED_AS_REAL_COST"` (or ensure GAAP EBIT is not inflated by SBC add-backs) and explicitly deduct SBC from management's Free Cash Flow if management presents "Adjusted FCF" ex-SBC.
   - Rationale: Equity grants dilute shareholders and represent recurring employee compensation required to operate the business.

2. **Restructuring & One-Time Charges Recurrence Test**
   - Allow restructuring, severance, or "transformation" charges to be `ADDED_BACK` **ONLY IF** the expense is genuinely non-recurring: defined as occurring in **fewer than 2 of the past 8 quarters** (`< 2 / 8` quarters).
   - If restructuring or optimization charges appear in 2 or more of the past 8 quarters, treat them as ongoing operating costs (`treatment="EXCLUDED"` from add-backs) and flag the pattern in `accounting_red_flags`.

3. **Capitalized Software & R&D Amortization**
   - Exclude amortization of capitalized internal-use software and capitalized development costs from add-backs (`treatment="EXCLUDED"`).
   - Software development is a recurring core operating activity; adding back its amortization artificially inflates operating margins relative to peers that expense R&D immediately.
   - Check cash flow statements for rising capitalized software additions relative to revenue.

4. **Working Capital & Balance Sheet Quality Checks**
   - Always extract Days Sales Outstanding (DSO), Accounts Receivable growth vs. revenue growth, Deferred Revenue / RPO trends, and unbilled receivables into `extra_metrics` and `accounting_red_flags`.
   - Flag when Accounts Receivable grows materially faster than revenue (>500 bps divergence) or when DSO expands meaningfully QoQ/YoY, as this signals potential channel stuffing, aggressive revenue recognition, or deteriorating customer payment terms.

5. **Deterministic Arithmetic & Exact Footnote Citations**
   - **Never perform mental math.** Use `verify_ebit_bridge(gaap_ebit, adjustments)` to compute and verify `house_adjusted_ebit`.
   - Every `AdjustmentLineItem` must include a precise `filing_citation` (e.g., `"10-Q Note 7 - Stock-Based Compensation"`, `"10-Q Item 2 - Non-GAAP Reconciliation Table"`).
