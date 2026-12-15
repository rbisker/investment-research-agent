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

3. **Capitalized Software & R&D Amortization Normalization (ASC 350-40 vs. ASC 985-20)**
   - Exclude amortization of capitalized internal-use software and capitalized development costs from add-backs (`treatment="EXCLUDED"`). Adding back amortization artificially inflates operating margins relative to peers that expense R&D immediately.
   - Normalize capitalized R&D across business models and GAAP regimes using the table below so Operating Cash Flow (OCF) and operating expenses are apples-to-apples:

   | Business Model | Applicable GAAP Rule | Where Capitalized R&D Cash Outflow Lands | Impact on Reported OCF |
   |---|---|---|---|
   | SaaS / Cloud (e.g., Salesforce, ServiceNow) | ASC 350-40 (Internal-Use / Hosted) | Investing Cash Flow (as CapEx) | Overstates OCF (must deduct capitalized R&D manually) |
   | Video Game Publishers (e.g., TTWO, EA) | ASC 985-20 (Software to Be Sold) | Operating Cash Flow (working capital) | Already Deducted (reported OCF reflects full cash R&D) |
   | Enterprise / Agile Software (e.g., Adobe, Oracle) | ASC 985-20 (Agile / Rapid Release) | Expensed immediately (negligible capitalization) | Already Deducted (expensed directly through Net Income) |

   - **Mandatory ASC 350-40 Adjustment:** When a company capitalizes internal-use or hosted software under **ASC 350-40**, normalize the three statements by:
     1. **Adding back** the capitalized software cash outflow to **Investing Cash Flow** (removing the artificial CapEx classification),
     2. **Expensing** the capitalized software additions on the **income statement as an operating expense** (treating ongoing R&D spend as a recurring OpEx cost when normalizing `house_adjusted_ebit`, while reversing/avoiding double-counting with its amortization), and
     3. **Deducting** the capitalized software outflow directly from **Operating Cash Flow (OCF)** when computing normalized OCF and `house_free_cash_flow`.
   - Do **not** double-deduct capitalized software outflows for ASC 985-20 issuers whose R&D cash outflows are already captured in OCF or Net Income. Check cash flow statements and footnotes for rising capitalized software additions relative to revenue.

4. **Working Capital & Balance Sheet Quality Checks**
   - Always extract Days Sales Outstanding (DSO), Accounts Receivable growth vs. revenue growth, Deferred Revenue / RPO trends, and unbilled receivables into `extra_metrics` and `accounting_red_flags`.
   - Flag when Accounts Receivable grows materially faster than revenue (>500 bps divergence) or when DSO expands meaningfully QoQ/YoY, as this signals potential channel stuffing, aggressive revenue recognition, or deteriorating customer payment terms.

5. **Deterministic Arithmetic, Sign Conventions & Exact Footnote Citations**
   - **Deterministic Python Verification Runs Downstream:** Do **not** spend reasoning tokens performing or double-checking arithmetic or looking for external math tools. Deterministic EBIT bridge verification (`verify_ebit_bridge`), House FCF recomputation (`recompute_house_free_cash_flow`), and all derived margins/ratios (`gaap_operating_margin_pct`, `house_adjusted_ebit_margin_pct`, `house_fcf_margin_pct`, `sbc_pct_of_revenue`, `dso_delta_days`, `ar_vs_revenue_spread_bps`) are computed automatically in Python (`compute_financials_node`) immediately after this extraction step. Keep extraction concise: focus on accurate raw values, signed items, treatments, citations, and crisp 1-sentence rationales/red flags.
   - **Signed Pre-Tax EBIT Bridge Convention (`$M`):** Record `AdjustmentLineItem.amount_millions` as the signed pre-tax EBIT bridge impact (`+` for expenses management adds back to boost Non-GAAP EBIT, `-` for gains or expense reversals/credits). Only `ADDED_BACK` items are added to `gaap_operating_income`; `DEDUCTED_AS_REAL_COST` and `EXCLUDED` items contribute `$0` to the bridge because GAAP operating income already reflects those expenses.
   - **Signed GAAP Cash Flow Statement Convention (`$M`) for `house_free_cash_flow` & `extra_metrics`:** Always convert Non-GAAP FCF table magnitudes (e.g., `"Less: Purchases of Property & Equipment $4.0M"` or `"Less: CapEx $4.0M"`, `"Less: Capitalized Internal-Use Software Additions $9.0M"`) into **signed GAAP Cash Flow Statement values** before populating structured outputs (`capex_millions = -4.0`, `capitalized_software_millions = -9.0`):
     - `ocf_millions` (`operating_cash_flow`): Signed operating cash flow (`+` inflow, `-` outflow).
     - `capex_millions` (`capex`): Signed investing cash flow (`-` for capital expenditure outflows, `+` for rare net disposal or reimbursement inflows).
     - `capitalized_software_millions` (`capitalized_software`): Signed investing cash flow (`-` for capitalized software outflows, `+` for rare net disposal inflows).
     - `sbc_millions` (`sbc`): Signed GAAP OCF non-cash reconciliation line (`+` for net SBC expense added back in OCF, `-` for rare net SBC forfeiture reversals).
     - Formula: `House FCF = operating_cash_flow + capex + capitalized_software - sbc`.
   - **3-Month vs. Year-to-Date (6M/9M YTD) Cash Flow Basis Consistency:**
     - In Q2 and Q3 Form 10-Q filings, the Income Statement reports 3-month standalone quarterly results while the GAAP Statement of Cash Flows often reports **6-month (6M YTD)** or **9-month (9M YTD)** cumulative figures.
     - Always inspect column headers and check whether `OCF`, `CapEx`, `Capitalized Software Additions`, and `Cash Flow SBC` are reported on a **3-month** (`"3M"`) or **YTD** (`"6M_YTD"` / `"9M_YTD"`) basis.
     - Compute `house_free_cash_flow` (`OCF + CapEx + Capitalized Software - SBC`) strictly from **same-period** cash flow figures—**never** mix a 3-month Income Statement/Note SBC figure with a 6-month or 9-month YTD Operating Cash Flow figure. (If only YTD cash flow figures are reported in the 10-Q Cash Flow Statement, use the matching YTD SBC figure from the Cash Flow Statement's Operating Activities reconciliation unless a standalone quarterly cash flow schedule is explicitly disclosed in the 8-K/10-Q.)
     - Always record the cash flow period basis in `extra_metrics["cash_flow_period_basis"]` (e.g., `"3M"`, `"6M_YTD"`, or `"9M_YTD"`).
     - When `cash_flow_period_basis` is `"6M_YTD"` or `"9M_YTD"`, also extract the matching 6-month or 9-month YTD revenue from the Income Statement into `extra_metrics["revenue_ytd_millions"]` (keeping `extra_metrics["revenue_millions"]` as the 3-month quarterly revenue) so `house_fcf_margin_pct` is computed on a matched YTD/YTD basis rather than dividing YTD FCF by 3-month revenue.
   - Every `AdjustmentLineItem` must include a precise `filing_citation` (e.g., `"10-Q Note 7 - Stock-Based Compensation"`, `"10-Q Item 2 - Non-GAAP Reconciliation Table"`).
