---
name: thesis-pressure-test
description: Pressure-test an existing investment thesis by decomposing it into falsifiable KPIs, hunting for disconfirming evidence across normalized financials and transcript signals, and grading each pillar with citations.
---

# Investment Thesis Pressure-Test Methodology

## Objective
Synthesize the normalized financial analysis (`NormalizedFinancials`) and earnings call analysis (`TranscriptAnalysis`) against the original `thesis_text` to produce an objective, adversarial `InvestmentMemo`.

## Synthesis Protocol

1. **Decompose Thesis into Falsifiable Pillars**
   - Break the investment thesis into discrete, testable pillars with explicit quantitative assumptions (e.g., *"NDR >= 115%"*, *"True FCF margin > 20%"*, *"Gross margin expansion via pricing power"*).
   - Preserve each pillar's `original_assumption` verbatim or accurately summarized so goalposts are never shifted.

2. **Hunt Actively for Disconfirming Evidence**
   - Adopt an adversarial investment-committee mindset: actively search both `NormalizedFinancials` and `TranscriptAnalysis` for data that falsifies or undermines each pillar.
   - Never accept management non-GAAP adjustments at face value when testing operating leverage or FCF pillars; evaluate against `house_adjusted_ebit`, `house_free_cash_flow`, and working-capital trends (`extra_metrics` and `accounting_red_flags`).
   - Pair quantitative deterioration (e.g., rising DSO, recurring restructuring, SBC drag) with qualitative signals (e.g., `EVASIVE_QA`, `HEDGING_LANGUAGE` on NDR or pricing).

3. **Grade Each Pillar Rigorously**
   - `INTACT`: Primary-source quantitative KPIs and management commentary confirm the original assumption with no material contradictions.
   - `WEAKENING`: Leading indicators, disclosure evasiveness, or margin/working-capital headwinds show meaningful drift away from the assumption, even if headline metrics appear resilient.
   - `BROKEN`: Normalized financials or transcript disclosures directly falsify the pillar's core quantitative or structural premise.

4. **Strict Citation & Actionable Diligence**
   - Every `ThesisPillarVerdict` must list both `supporting_evidence` and `disconfirming_evidence`, backed by primary-source `citations` (filing footnotes, financial tables, and transcript speaker quotes).
   - Set `overall_thesis_status` (`INTACT`, `NEEDS_REVIEW`, or `BROKEN`) consistently with pillar verdicts—if any core pillar is `BROKEN`, the overall thesis cannot be `INTACT`.
   - Conclude with concrete `recommended_follow_up_questions` targeting unresolved gaps and `unanswered_analyst_questions`.
