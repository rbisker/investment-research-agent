---
name: earnings-red-flags
description: Analyze earnings call transcripts to contrast prepared remarks against Q&A, detect qualitative hedging and evasive answers, and cross-check working-capital commentary.
---

# Earnings Call Red-Flag Detection Methodology

## Objective
Evaluate management credibility, operational momentum, and disclosure quality in quarterly earnings transcripts to produce `TranscriptAnalysis`.

## Analytical Protocol

1. **Contrast Prepared Remarks vs. Q&A**
   - Compare the tone, specificity, and KPI framing in the CEO/CFO prepared remarks against unscripted analyst Q&A responses.
   - Flag discrepancies where prepared remarks highlight headline wins ("record pipeline", "strong demand") while Q&A reveals underlying friction (elongating deal cycles, delayed expansions, discounting, or seat contraction).

2. **Detect Quantitative-to-Qualitative Hedging Shifts**
   - Classify instances where management avoids giving hard metrics (e.g., exact Net Dollar Retention, cohort churn, or win rates) and retreats into qualitative caveats as `HEDGING_LANGUAGE` or `GUIDANCE_CAVEAT`.
   - Watch for classic hedging phrases including (but not limited to): *"macro uncertainty"*, *"elongated sales cycles"*, *"more measured pace of expansion"*, *"budget scrutiny"*, *"timing of renewals"*, *"fx/currency headwinds"*, and *"front-loaded vs. back-end weighted"*.

3. **Identify Dodged & Evasive Analyst Questions**
   - Track every multi-part or direct quantitative question asked by sell-side analysts.
   - If management pivots to an unrelated talking point, answers only the benign half of a two-part question, or deflects a direct metric inquiry, log a `TranscriptSignal` with `signal_type="EVASIVE_QA"` and add the unanswered question to `unanswered_analyst_questions`.

4. **Flag Withdrawn Metrics & Reporting-Frequency Changes (`WITHDRAWN_METRIC`)**
   - Whenever management states they will no longer provide a specific metric or will change/reduce the frequency with which it is reported (e.g., a streaming company announcing it will no longer provide quarterly subscriber numbers, or shifting a quarterly KPI to annual disclosure), log a `TranscriptSignal` with `signal_type="WITHDRAWN_METRIC"`, quoting the disclosure change verbatim. If stated while declining to share a current-period figure asked by an analyst, also add that question to `unanswered_analyst_questions`.

5. **Cross-Check Working-Capital & Cash-Collection Commentary**
   - Scrutinize CFO remarks on billings, collections, DSO, payment terms, and multi-year upfront vs. annual billing changes.
   - Flag rationalizations for rising receivables or slower cash conversion (e.g., blaming "enterprise billing seasonality" or "larger deals closing in the final week of the quarter") so they can be cross-checked against the 10-Q balance sheet and footnotes.

6. **Evidence & Tone Verdict Discipline**
   - Anchor every `TranscriptSignal` in a verbatim `quote` and exact `speaker` attribution.
   - Set `overall_tone_shift` to `"DETERIORATING"` if Q&A defensiveness, hedging, withdrawn metrics, or unanswered KPI questions undermine the prepared remarks narrative.
