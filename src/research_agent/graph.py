"""Multi-agent LangGraph research pipeline with parallel fan-out and barrier fan-in."""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, cast

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from research_agent.compute_financials import compute_financials_node
from research_agent.edgar_loader import (
    PendingPeriodicFilingError,
    load_live_edgar_packet,
)
from research_agent.llm_client import (
    DEFAULT_FALLBACK_MODEL_NAME,
    DEFAULT_LLM_MAX_TOKENS,
    DEFAULT_LLM_MAX_TOKENS_CAP,
    DEFAULT_MODEL_NAME,
    DEFAULT_OPENROUTER_BASE_URL,
    DEFAULT_STAGE_REASONING_EFFORT,
    VALID_REASONING_EFFORTS,
    ResearchCancelledError,
    _check_cancelled,
    _invoke_structured,
    _is_token_limit_error,
    _resolve_llm_with_fallback,
    _with_bumped_max_tokens,
    resolve_fallback_model,
    resolve_reasoning_effort,
)
from research_agent.schemas import (
    FilingAuditRecord,
    FilingDiffAnalysis,
    InvestmentMemo,
    NormalizedFinancials,
    ResearchState,
    TranscriptAnalysis,
    TranscriptAuditRecord,
    derive_overall_thesis_status,
)
from research_agent.skill_loader import get_skill_prompt
from research_agent.tools import (
    fetch_financial_documents,
    fetch_investment_thesis,
    has_local_fixture,
    read_optional_filing_diff,
)
from research_agent.transcript_loader import (
    TranscriptProvider,
    extract_transcript_period_and_date,
    load_transcript_with_metadata,
    read_transcript_file,
)

__all__ = [
    "DEFAULT_FALLBACK_MODEL_NAME",
    "DEFAULT_LLM_MAX_TOKENS",
    "DEFAULT_LLM_MAX_TOKENS_CAP",
    "DEFAULT_MODEL_NAME",
    "DEFAULT_OPENROUTER_BASE_URL",
    "DEFAULT_STAGE_REASONING_EFFORT",
    "NODE_PROGRESS",
    "VALID_REASONING_EFFORTS",
    "ResearchCancelledError",
    "build_research_graph",
    "resolve_fallback_model",
    "resolve_reasoning_effort",
    "run_research",
]

DEFAULT_MAX_TRANSCRIPT_CHARS = 36_000
DEFAULT_COMPACT_TRANSCRIPT_CHARS = 18_000
DEFAULT_MAX_FILING_DIFF_CHARS = 32_000
DEFAULT_COMPACT_FILING_DIFF_CHARS = 16_000

logger = logging.getLogger(__name__)

_QA_HEADING_RE = re.compile(
    r"(?im)^(?:#+\s*)?(?:question[- ]and[- ]answer|questions\s+and\s+answers|q\s*&\s*a)\b"
)

NODE_PROGRESS: dict[str, tuple[int, str]] = {
    "financial_analysis_node": (40, "Completed SEC filing & non-GAAP financial analysis"),
    "compute_financials_node": (55, "Verified deterministic EBIT/FCF math & financial overrides"),
    "transcript_analysis_node": (75, "Completed earnings call transcript analysis"),
    "filing_diff_node": (95, "Completed SEC filing redline diff analysis"),
    "thesis_synthesis_node": (100, "Synthesized final investment research memo"),
}

_NODE_PROGRESS_WEIGHTS: dict[str, int] = {
    "financial_analysis_node": 20,
    "compute_financials_node": 15,
    "transcript_analysis_node": 20,
    "filing_diff_node": 20,
}

_APPEND_LIST_STATE_KEYS: frozenset[str] = frozenset({"errors", "audit_trail"})


def _slice_at_line_boundary(text: str, limit: int) -> str:
    """Return a prefix of ``text`` up to ``limit`` chars, breaking cleanly on a newline."""
    if len(text) <= limit:
        return text
    return text[:limit].rsplit("\n", 1)[0].strip() or text[:limit]


def _prepare_transcript_for_analysis(
    transcript_text: str,
    max_chars: int = DEFAULT_MAX_TRANSCRIPT_CHARS,
) -> str:
    """Condense oversized transcripts while preserving header, prepared remarks, and Q&A.

    Allocates ~65% of the character budget to analyst Q&A when a Q&A section is
    detected (or falls back to 35% head + 65% tail) so evasive-answer red flags
    are retained within context/output budgets.
    """
    if len(transcript_text) <= max_chars:
        return transcript_text

    lines = transcript_text.splitlines()
    header = "\n".join(lines[:3]).strip()
    body = "\n".join(lines[3:]).strip() if len(lines) > 3 else ""
    marker = "\n\n[... condensed for context budget; Q&A preserved ...]\n\n"
    budget = max(1000, max_chars - len(header) - len(marker) - 4)

    qa_match = _QA_HEADING_RE.search(body)
    if qa_match:
        prepared = body[: qa_match.start()].strip()
        qa = body[qa_match.start() :].strip()
        qa_budget = int(budget * 0.65)
        qa_slice = _slice_at_line_boundary(qa, qa_budget)
        # Reclaim unused Q&A budget so prepared remarks can expand when Q&A is short.
        prep_budget = budget - len(qa_slice)
        prep_slice = _slice_at_line_boundary(prepared, prep_budget)
        return f"{header}\n\n{prep_slice}{marker}{qa_slice}".strip()

    prep_budget = int(budget * 0.35)
    tail_budget = budget - prep_budget
    prep_slice = _slice_at_line_boundary(body, prep_budget)
    tail_raw = body[-tail_budget:]
    # Drop any partial first line in the tail slice.
    tail_slice = tail_raw.split("\n", 1)[1].strip() if "\n" in tail_raw else tail_raw
    return f"{header}\n\n{prep_slice}{marker}{tail_slice}".strip()


def _node_error(
    node_name: str,
    ticker: str,
    exc: Exception,
    **fallback_fields: Any,
) -> dict[str, Any]:
    """Log an unexpected node exception and return fallback state with ``errors``."""
    err_msg = f"{node_name} failed for '{ticker}': {exc}"
    logger.error("%s", err_msg)
    return {**fallback_fields, "errors": [err_msg]}


# ---------------------------------------------------------------------------
# Financial Analysis Node Helpers
# ---------------------------------------------------------------------------


def _load_financial_context(
    ticker: str,
    state: ResearchState,
) -> tuple[str, list[FilingAuditRecord], list[str], str]:
    """Load fixture or live SEC EDGAR documents along with provenance metadata.

    Reuses ``state['preloaded_edgar_packet']`` from ``run_research`` when present
    to avoid hitting SEC EDGAR twice; falls back to loading live filings when
    the compiled graph is invoked directly.
    """
    if has_local_fixture(ticker):
        documents_text = fetch_financial_documents.invoke({"ticker": ticker})
        audit_entries = [f"Ingested local fixture financial documents for '{ticker}'."]
        meta_note = f" Filing provenance: source=local_fixture, ticker={ticker}."
        return documents_text, [], audit_entries, meta_note

    packet = state.get("preloaded_edgar_packet")
    if isinstance(packet, Mapping) and packet.get("__edgar_error__"):
        raise RuntimeError(str(packet["__edgar_error__"]))
    if packet is None:
        packet = load_live_edgar_packet(
            ticker,
            footnote_topics=state.get("footnote_topics"),
            extra_footnote_keywords=state.get("extra_footnote_keywords"),
        )

    documents_text = packet["filing_text"]
    source_filings = [
        FilingAuditRecord.model_validate(rec) for rec in (packet.get("source_filings") or [])
    ]
    audit_entries = [
        (
            f"Ingested SEC {rec.form} (filed {rec.filing_date or 'Unknown'}, "
            f"period {rec.period_of_report or 'N/A'}, "
            f"accession {rec.accession_number or 'N/A'}): "
            f"{rec.description or 'SEC filing'}"
        )
        for rec in source_filings
    ]

    meta_note = ""
    if source_filings:
        filing_summaries = "; ".join(
            f"form={rec.form}, "
            f"period={rec.period_of_report or 'Unknown'}, "
            f"filed={rec.filing_date or 'Unknown'}, "
            f"accession={rec.accession_number or 'Unknown'}"
            for rec in source_filings
        )
        meta_note = f" Filing provenance: source=sec_edgar; {filing_summaries}."

    for warning in packet.get("warnings") or []:
        audit_entries.append(f"[WARNING] {warning}")
        meta_note = f"{meta_note} Pending filing note: {warning}"

    return documents_text, source_filings, audit_entries, meta_note


def _build_financial_messages(
    ticker: str,
    documents_text: str,
    meta_note: str,
) -> list[Any]:
    """Construct System + Human messages for financial normalization extraction."""
    skill_prompt = get_skill_prompt("non-gaap-adjustments")
    system_msg = SystemMessage(
        content=(
            f"{skill_prompt}\n\n"
            "You are executing the Financial Normalization step of an institutional "
            "equity research workflow. Reconcile GAAP figures against management "
            "non-GAAP claims across all available sources (SEC 10-Q/10-K filings, "
            "earnings press releases, and IR presentations when present)."
            f"{meta_note}\n\n"
            "Include key quantitative metrics in `extra_metrics` such as "
            "`revenue_millions` (3M quarterly), `revenue_ytd_millions` (matching "
            "6M/9M YTD revenue when cash flows are YTD), `cash_flow_period_basis` "
            "('3M', '6M_YTD', or '9M_YTD'), `dso_days`, `prior_dso_days`, `ar_yoy_pct`, "
            "`revenue_yoy_pct`, `rpo_yoy_pct`, `ocf_millions`, `capex_millions` "
            "(negative for outflows), `capitalized_software_millions` (negative for "
            "outflows), and `sbc_millions` (positive for OCF add-back, negative for "
            "forfeiture reversals) when disclosed, following GAAP Cash Flow Statement "
            "sign conventions."
        )
    )
    human_msg = HumanMessage(
        content=(
            f"Analyze all financial documents below for ticker '{ticker}' and produce "
            "the structured NormalizedFinancials output.\n\n"
            f"{documents_text}"
        )
    )
    return [system_msg, human_msg]


def _financial_analysis_node(
    state: ResearchState,
    *,
    llm: Any | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Ingest filings and normalize financial figures using an LLM.

    Loads the ``non-gaap-adjustments`` skill and SEC/fixture documents, extracts
    ``NormalizedFinancials`` via structured output, and clears the transient
    ``preloaded_edgar_packet`` payload once consumed.
    """
    ticker = state["ticker"].strip().upper()
    fallback_fields: dict[str, Any] = {
        "financials": None,
        "source_filings": [],
        "preloaded_edgar_packet": None,
    }
    try:
        _check_cancelled(cancel_event)
        documents_text, source_filings, audit_entries, meta_note = _load_financial_context(
            ticker, state
        )
        messages = _build_financial_messages(ticker, documents_text, meta_note)
        client, fallback_client = _resolve_llm_with_fallback(llm, stage="financial")
        financials = _invoke_structured(
            client,
            NormalizedFinancials,
            messages,
            fallback_llm=fallback_client,
            cancel_event=cancel_event,
        )
        _check_cancelled(cancel_event)
        return {
            "financials": financials,
            "source_filings": source_filings,
            # Drop large raw filing text from state after extraction completes.
            "preloaded_edgar_packet": None,
            "audit_trail": audit_entries,
        }
    except ResearchCancelledError:
        raise
    except PendingPeriodicFilingError as exc:
        msg = str(exc)
        logger.warning("%s", msg)
        return {
            **fallback_fields,
            "halted_reason": msg,
            "audit_trail": [f"[WARNING] {msg}"],
        }
    except Exception as exc:  # noqa: BLE001
        return _node_error("financial_analysis_node", ticker, exc, **fallback_fields)


def _compute_node(
    state: ResearchState,
    *,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Run deterministic financial computation with cancellation checkpoints."""
    _check_cancelled(cancel_event)
    result = compute_financials_node(state)
    _check_cancelled(cancel_event)
    return result


# ---------------------------------------------------------------------------
# Transcript Analysis Node Helpers
# ---------------------------------------------------------------------------


def _resolve_node_transcript(
    state: ResearchState,
    ticker: str,
) -> tuple[str, TranscriptAuditRecord | None]:
    """Resolve transcript text and audit metadata from state or configured provider.

    When ``state['transcript_text']`` is ``None`` (direct graph invocation outside
    ``run_research``), delegates to ``load_transcript_with_metadata``. When inline
    text is supplied without metadata, infers quarter/date headers directly.
    """
    raw_transcript = state.get("transcript_text")
    raw_meta = state.get("transcript_metadata")
    transcript_metadata = (
        TranscriptAuditRecord.model_validate(raw_meta) if raw_meta is not None else None
    )

    if raw_transcript is None:
        return load_transcript_with_metadata(ticker)

    transcript_text = raw_transcript.strip()
    if transcript_text and transcript_metadata is None:
        quarter, transcript_date = extract_transcript_period_and_date(transcript_text)
        transcript_metadata = TranscriptAuditRecord(
            source="inline",
            quarter=quarter,
            transcript_date=transcript_date,
        )
    return transcript_text, transcript_metadata


def _build_transcript_messages(
    ticker: str,
    skill_prompt: str,
    text_chunk: str,
    meta_note: str,
    *,
    strict_concise: bool,
) -> list[Any]:
    """Construct System + Human messages for earnings transcript red-flag extraction."""
    concise_rule = (
        "CRITICAL: Keep output ultra-concise (at most 5 TranscriptSignal items, "
        "brief 1-sentence quotes <= 30 words each) so the JSON stays within "
        "output token limits."
        if strict_concise
        else (
            "Keep output concise to avoid token limits: return the 5-10 most "
            "material TranscriptSignal items with focused verbatim quotes "
            "(1-2 sentences, <= 50 words each) and crisp 1-2 sentence implications."
        )
    )
    system_msg = SystemMessage(
        content=(
            f"{skill_prompt}\n\n"
            "You are executing the Earnings Transcript Red-Flag step of an "
            "institutional equity research workflow. Extract verbatim quotes, "
            "speaker attributions, hedging/evasive Q&A signals, withdrawn or "
            "reduced-frequency metrics (`WITHDRAWN_METRIC`), and unanswered "
            f"analyst questions.{meta_note}\n\n{concise_rule}"
        )
    )
    human_msg = HumanMessage(
        content=(
            f"Analyze the earnings call transcript below for ticker '{ticker}' and "
            "produce the structured TranscriptAnalysis output.\n\n"
            f"{text_chunk}"
        )
    )
    return [system_msg, human_msg]


def _finalize_transcript_metadata(
    analysis: TranscriptAnalysis,
    transcript_metadata: TranscriptAuditRecord | None,
) -> tuple[TranscriptAnalysis, TranscriptAuditRecord | None, list[str]]:
    """Backfill quarter/date provenance between ``TranscriptAuditRecord`` and analysis."""
    if transcript_metadata is None:
        return analysis, None, []

    resolved_quarter = transcript_metadata.quarter or analysis.transcript_quarter
    resolved_date = transcript_metadata.transcript_date or analysis.transcript_date
    updated_metadata = transcript_metadata.model_copy(
        update={"quarter": resolved_quarter, "transcript_date": resolved_date}
    )
    updated_analysis = analysis.model_copy(
        update={"transcript_quarter": resolved_quarter, "transcript_date": resolved_date}
    )
    audit_entries = [
        (
            f"Evaluated earnings transcript (source={updated_metadata.source}, "
            f"quarter={resolved_quarter or 'N/A'}, "
            f"date={resolved_date or 'N/A'}, "
            f"reference={updated_metadata.reference or 'N/A'})."
        )
    ]
    return updated_analysis, updated_metadata, audit_entries


def _transcript_analysis_node(
    state: ResearchState,
    *,
    llm: Any | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Analyze earnings call transcripts for hedging, evasion, and Q&A signals.

    Skips LLM execution cleanly when no transcript text is available. On an
    initial token-limit failure, condenses the transcript further and bumps
    output ``max_tokens`` before retrying with stricter conciseness instructions.
    """
    ticker = state["ticker"].strip().upper()
    try:
        _check_cancelled(cancel_event)
        transcript_text, transcript_metadata = _resolve_node_transcript(state, ticker)
        if not transcript_text:
            return {"transcript_analysis": None, "transcript_metadata": None}

        skill_prompt = get_skill_prompt("earnings-red-flags")
        meta_note = ""
        if transcript_metadata is not None:
            meta_note = (
                f" Transcript provenance: source={transcript_metadata.source}, "
                f"quarter={transcript_metadata.quarter or 'Unknown'}, "
                f"date={transcript_metadata.transcript_date or 'Unknown'}."
            )

        client, fallback_client = _resolve_llm_with_fallback(llm, stage="transcript")
        budgeted_transcript = _prepare_transcript_for_analysis(
            transcript_text, max_chars=DEFAULT_MAX_TRANSCRIPT_CHARS
        )

        try:
            analysis = _invoke_structured(
                client,
                TranscriptAnalysis,
                _build_transcript_messages(
                    ticker,
                    skill_prompt,
                    budgeted_transcript,
                    meta_note,
                    strict_concise=False,
                ),
                retry_on_token_limit=False,
                fallback_llm=fallback_client,
                cancel_event=cancel_event,
            )
        except ResearchCancelledError:
            raise
        except Exception as first_exc:
            if not _is_token_limit_error(first_exc):
                raise
            _check_cancelled(cancel_event)
            retry_client, bumped = _with_bumped_max_tokens(client)
            logger.warning(
                "transcript_analysis_node hit token limit for '%s'; retrying with "
                "condensed %d-char transcript%s.",
                ticker,
                DEFAULT_COMPACT_TRANSCRIPT_CHARS,
                f" and max_tokens={bumped}" if bumped is not None else "",
            )
            compact_transcript = _prepare_transcript_for_analysis(
                transcript_text, max_chars=DEFAULT_COMPACT_TRANSCRIPT_CHARS
            )
            analysis = _invoke_structured(
                retry_client,
                TranscriptAnalysis,
                _build_transcript_messages(
                    ticker,
                    skill_prompt,
                    compact_transcript,
                    meta_note,
                    strict_concise=True,
                ),
                fallback_llm=fallback_client,
                cancel_event=cancel_event,
            )

        _check_cancelled(cancel_event)
        analysis, transcript_metadata, audit_entries = _finalize_transcript_metadata(
            analysis, transcript_metadata
        )
        return {
            "transcript_analysis": analysis,
            "transcript_metadata": transcript_metadata,
            "audit_trail": audit_entries,
        }
    except ResearchCancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        return _node_error("transcript_analysis_node", ticker, exc, transcript_analysis=None)


# ---------------------------------------------------------------------------
# SEC Filing Redline Diff Node Helpers
# ---------------------------------------------------------------------------


def _resolve_node_filing_diff(state: ResearchState, ticker: str) -> str:
    """Resolve deterministic SEC filing diff text from state, fixture, or EDGAR packet."""
    raw_diff = state.get("filing_diff_text")
    if raw_diff is not None:
        return str(raw_diff).strip()

    if has_local_fixture(ticker):
        return read_optional_filing_diff(ticker)

    packet = state.get("preloaded_edgar_packet")
    if isinstance(packet, Mapping):
        return str(packet.get("filing_diff_text") or "").strip()

    return ""


def _build_filing_diff_messages(
    ticker: str,
    skill_prompt: str,
    diff_chunk: str,
    *,
    strict_concise: bool,
) -> list[Any]:
    """Construct System + Human messages for SEC filing redline diff analysis."""
    concise_rule = (
        "CRITICAL: Keep output ultra-concise (at most 5 FilingDiffSignal items, "
        "brief excerpts <= 35 words each) so JSON stays within output token limits."
        if strict_concise
        else (
            "Keep output concise: report the 4-8 most material FilingDiffSignal items "
            "with focused verbatim excerpts (<= 50 words each) and crisp 1-2 sentence "
            "implications. Classify neutral updates honestly as BENIGN_OR_PROCEDURAL."
        )
    )
    system_msg = SystemMessage(
        content=(
            f"{skill_prompt}\n\n"
            "You are executing the SEC Filing Redline Diff Analysis step of an institutional "
            "equity research workflow. Inspect deterministic diffs against prior periodic "
            "filings, classify each change accurately, and avoid fabricating negative red "
            f"flags from benign compliance edits.\n\n{concise_rule}"
        )
    )
    human_msg = HumanMessage(
        content=(
            f"Analyze the deterministic SEC filing redlines below for ticker '{ticker}' "
            "and produce the structured FilingDiffAnalysis output.\n\n"
            f"{diff_chunk}"
        )
    )
    return [system_msg, human_msg]


def _filing_diff_node(
    state: ResearchState,
    *,
    llm: Any | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Analyze deterministic prior-filing redlines to surface material prose/policy shifts."""
    ticker = state["ticker"].strip().upper()
    try:
        _check_cancelled(cancel_event)
        compared_records = [
            FilingAuditRecord.model_validate(rec)
            for rec in (state.get("compared_filings") or [])
        ]
        if not compared_records:
            packet = state.get("preloaded_edgar_packet")
            if isinstance(packet, Mapping):
                compared_records = [
                    FilingAuditRecord.model_validate(rec)
                    for rec in (packet.get("compared_source_filings") or [])
                ]

        compared_audit_entries = [
            (
                f"Compared prior SEC {rec.form} for redline diffing "
                f"(filed {rec.filing_date or 'Unknown'}, "
                f"period {rec.period_of_report or 'N/A'}, "
                f"accession {rec.accession_number or 'N/A'}): "
                f"{rec.description or 'Prior periodic filing'}"
            )
            for rec in compared_records
        ]

        diff_text = _resolve_node_filing_diff(state, ticker)
        if not diff_text:
            empty_result: dict[str, Any] = {"filing_diff_analysis": None}
            if compared_audit_entries:
                empty_result["audit_trail"] = [
                    f"{entry} [No material redline changes detected]"
                    for entry in compared_audit_entries
                ]
            return empty_result

        skill_prompt = get_skill_prompt("filing-redlines")
        client, fallback_client = _resolve_llm_with_fallback(llm, stage="filing_diff")
        budgeted_diff = _slice_at_line_boundary(diff_text, DEFAULT_MAX_FILING_DIFF_CHARS)

        try:
            analysis = _invoke_structured(
                client,
                FilingDiffAnalysis,
                _build_filing_diff_messages(
                    ticker, skill_prompt, budgeted_diff, strict_concise=False
                ),
                retry_on_token_limit=False,
                fallback_llm=fallback_client,
                cancel_event=cancel_event,
            )
        except ResearchCancelledError:
            raise
        except Exception as first_exc:
            if not _is_token_limit_error(first_exc):
                raise
            _check_cancelled(cancel_event)
            retry_client, bumped = _with_bumped_max_tokens(client)
            logger.warning(
                "filing_diff_node hit token limit for '%s'; retrying with condensed "
                "%d-char diff%s.",
                ticker,
                DEFAULT_COMPACT_FILING_DIFF_CHARS,
                f" and max_tokens={bumped}" if bumped is not None else "",
            )
            compact_diff = _slice_at_line_boundary(
                diff_text, DEFAULT_COMPACT_FILING_DIFF_CHARS
            )
            analysis = _invoke_structured(
                retry_client,
                FilingDiffAnalysis,
                _build_filing_diff_messages(
                    ticker, skill_prompt, compact_diff, strict_concise=True
                ),
                fallback_llm=fallback_client,
                cancel_event=cancel_event,
            )

        _check_cancelled(cancel_event)
        compared_label = ", ".join(analysis.compared_filings) or "prior periodic filings"
        audit_entry = (
            f"Evaluated SEC filing redlines for {analysis.current_filing} vs. {compared_label} "
            f"({len(analysis.signals)} signal(s), risk={analysis.overall_diff_risk})."
        )
        return {
            "filing_diff_analysis": analysis,
            "audit_trail": [*compared_audit_entries, audit_entry],
        }
    except ResearchCancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        return _node_error("filing_diff_node", ticker, exc, filing_diff_analysis=None)


# ---------------------------------------------------------------------------
# Thesis Synthesis Node Helpers
# ---------------------------------------------------------------------------


def _detect_filing_transcript_date_gap(
    source_filings: Sequence[FilingAuditRecord],
    transcript_metadata: TranscriptAuditRecord | None,
) -> str | None:
    """Warn if an evaluated call transcript is >14 days newer than the latest 10-Q/10-K."""
    periodic_records = [
        rec for rec in source_filings if rec.form.upper().startswith(("10-Q", "10-K"))
    ]
    if (
        not periodic_records
        or transcript_metadata is None
        or not transcript_metadata.transcript_date
        or not periodic_records[0].filing_date
    ):
        return None

    try:
        t_dt = datetime.strptime(transcript_metadata.transcript_date[:10], "%Y-%m-%d").date()
        p_dt = datetime.strptime(periodic_records[0].filing_date[:10], "%Y-%m-%d").date()
    except ValueError:
        return None

    if (t_dt - p_dt).days <= 14:
        return None

    return (
        f"Transcript call date ({t_dt.isoformat()}) is {(t_dt - p_dt).days} days "
        f"after the latest filed {periodic_records[0].form} "
        f"(filed {p_dt.isoformat()}, period {periodic_records[0].period_of_report or 'N/A'}); "
        "the corresponding 10-Q/10-K for that call may not be filed yet."
    )


def _build_synthesis_messages(
    *,
    ticker: str,
    thesis_text: str,
    financials: NormalizedFinancials | None,
    transcript_analysis: TranscriptAnalysis | None,
    filing_diff_analysis: FilingDiffAnalysis | None,
    upstream_errors: Sequence[str],
    source_filings: Sequence[FilingAuditRecord],
    transcript_metadata: TranscriptAuditRecord | None,
    period_warnings: Sequence[str],
) -> list[Any]:
    """Construct System + Human messages for final investment memo synthesis."""
    skill_prompt = get_skill_prompt("thesis-pressure-test")

    financials_json = (
        financials.model_dump_json(indent=2)
        if financials is not None
        else "UNAVAILABLE (financial analysis branch failed or produced no output)"
    )
    if transcript_analysis is not None:
        transcript_json = transcript_analysis.model_dump_json(indent=2)
    elif any("transcript_analysis_node failed" in err for err in upstream_errors):
        transcript_json = "UNAVAILABLE (transcript analysis branch failed)"
    else:
        transcript_json = (
            "NOT PROVIDED (no earnings transcript available; synthesize strictly "
            "from SEC filings and verified normalized financials)"
        )
    if filing_diff_analysis is not None:
        filing_diff_json = filing_diff_analysis.model_dump_json(indent=2)
    elif any("filing_diff_node failed" in err for err in upstream_errors):
        filing_diff_json = "UNAVAILABLE (filing diff analysis branch failed)"
    else:
        filing_diff_json = (
            "NOT PROVIDED (no prior-filing redline diffs available or no material changes detected)"
        )
    errors_block = "\n".join(f"- {err}" for err in upstream_errors) if upstream_errors else "None"

    if thesis_text:
        mode_instruction = (
            "OPERATING MODE: THESIS MODE. Decompose the investment thesis into "
            "falsifiable pillars, grade each pillar ('INTACT', 'AT-RISK', or 'BROKEN') "
            "against the verified house-normalized financials, transcript signals, and "
            "filing redlines, and roll up overall_thesis_status. Cite specific filing "
            "diff sections/comparisons when relevant, and do NOT downgrade a pillar "
            "solely because of filing edits unless the change carries a direct negative "
            "implication for that pillar."
        )
        thesis_section = thesis_text
    else:
        mode_instruction = (
            "OPERATING MODE: QUARTERLY TAKEAWAY MODE (no thesis provided). "
            "You MUST set `pillar_verdicts = []` and `overall_thesis_status = "
            '"UNSPECIFIED"`. Do NOT fabricate or infer thesis pillars. Instead, '
            "synthesize the quarter's primary fundamental, accounting-quality, "
            "filing-redline, and management-commentary takeaways into `executive_summary`, "
            "`key_financial_takeaways` (5-7 concrete, citation-backed bullets covering "
            "GAAP vs. House EBIT/FCF bridges, ASC 350-40/SBC/restructuring impacts, "
            "gross margin & RPO/working-capital trends, material SEC filing redlines, "
            "and transcript tone/guidance/withdrawn-metric/evasive Q&A signals if present), "
            "and `recommended_follow_up_questions`."
        )
        thesis_section = (
            "NOT PROVIDED — operating in Quarterly Takeaway Mode "
            "(set pillar_verdicts=[] and overall_thesis_status='UNSPECIFIED')."
        )

    provenance_block = (
        "\n".join(
            f"- {rec.form} | Filed: {rec.filing_date} | "
            f"Period: {rec.period_of_report or 'N/A'} | "
            f"Accession: {rec.accession_number}"
            for rec in source_filings
        )
        if source_filings
        else "Local fixture documents (no live SEC EDGAR filings)"
    )
    transcript_provenance = (
        f"Source: {transcript_metadata.source} | "
        f"Quarter: {transcript_metadata.quarter or 'N/A'} | "
        f"Call Date: {transcript_metadata.transcript_date or 'N/A'} | "
        f"Reference: {transcript_metadata.reference or 'N/A'}"
        if transcript_metadata is not None
        else "None (no earnings transcript evaluated)"
    )
    warnings_block = (
        "\n".join(f"- {w}" for w in period_warnings) if period_warnings else "None"
    )

    system_msg = SystemMessage(
        content=(
            f"{skill_prompt}\n\n"
            "You are executing the Thesis Synthesis step of an institutional equity "
            f"research workflow.\n{mode_instruction}\n"
            "When citing SEC filings, filing redline diffs, or management earnings commentary, "
            "reference the exact filing dates, compared filings, and transcript quarter/date."
        )
    )
    human_msg = HumanMessage(
        content=(
            f"Synthesize the InvestmentMemo for ticker '{ticker}'.\n\n"
            f"### SEC Filing Provenance\n{provenance_block}\n\n"
            f"### Earnings Transcript Provenance\n{transcript_provenance}\n\n"
            f"### Filing & Period Alignment Warnings\n{warnings_block}\n\n"
            f"### Investment Thesis\n{thesis_section}\n\n"
            f"### Verified NormalizedFinancials\n{financials_json}\n\n"
            f"### TranscriptAnalysis\n{transcript_json}\n\n"
            f"### FilingDiffAnalysis\n{filing_diff_json}\n\n"
            f"### Upstream Pipeline Errors\n{errors_block}"
        )
    )
    return [system_msg, human_msg]


def _apply_memo_safeguards(
    memo: InvestmentMemo,
    thesis_text: str,
    source_filings: list[FilingAuditRecord],
    compared_filings: list[FilingAuditRecord],
    transcript_metadata: TranscriptAuditRecord | None,
) -> InvestmentMemo:
    """Enforce deterministic provenance propagation and thesis roll-up rules.

    Guarantees SEC/transcript provenance cannot be altered by the LLM, forces
    ``UNSPECIFIED`` with empty pillars in Quarterly Takeaway Mode, and applies
    ``derive_overall_thesis_status`` deterministically across pillar verdicts.
    """
    memo_updates: dict[str, Any] = {
        "source_filings": source_filings,
        "compared_filings": compared_filings,
        "transcript_metadata": transcript_metadata,
    }
    if not thesis_text:
        memo_updates["pillar_verdicts"] = []
        memo_updates["overall_thesis_status"] = "UNSPECIFIED"
    elif memo.pillar_verdicts:
        memo_updates["overall_thesis_status"] = derive_overall_thesis_status(
            memo.pillar_verdicts
        )
    return memo.model_copy(update=memo_updates)


def _thesis_synthesis_node(
    state: ResearchState,
    *,
    llm: Any | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Synthesize normalized financials and transcript signals into an InvestmentMemo.

    Executes once after both parallel branches converge, selects Thesis Mode vs.
    Quarterly Takeaway Mode based on ``thesis_text``, checks for 14-day filing vs.
    call date gaps, and enforces deterministic memo safeguards.
    """
    ticker = state["ticker"].strip().upper()
    try:
        _check_cancelled(cancel_event)
        thesis_text = (state.get("thesis_text") or "").strip()
        if state.get("halted_reason"):
            return {"thesis_text": thesis_text, "final_memo": None}

        if not thesis_text and has_local_fixture(ticker):
            thesis_text = fetch_investment_thesis.invoke({"ticker": ticker})

        source_filings = [
            FilingAuditRecord.model_validate(rec)
            for rec in (state.get("source_filings") or [])
        ]
        compared_filings = [
            FilingAuditRecord.model_validate(rec)
            for rec in (state.get("compared_filings") or [])
        ]
        raw_transcript_meta = state.get("transcript_metadata")
        transcript_metadata = (
            TranscriptAuditRecord.model_validate(raw_transcript_meta)
            if raw_transcript_meta is not None
            else None
        )

        period_warnings = [
            str(entry).removeprefix("[WARNING]").strip()
            for entry in (state.get("audit_trail") or [])
            if str(entry).startswith("[WARNING]")
        ]
        new_audit_warnings: list[str] = []
        mismatch_msg = _detect_filing_transcript_date_gap(
            source_filings, transcript_metadata
        )
        if mismatch_msg is not None:
            logger.warning("%s", mismatch_msg)
            period_warnings.append(mismatch_msg)
            new_audit_warnings.append(f"[WARNING] {mismatch_msg}")

        messages = _build_synthesis_messages(
            ticker=ticker,
            thesis_text=thesis_text,
            financials=state.get("financials"),
            transcript_analysis=state.get("transcript_analysis"),
            filing_diff_analysis=state.get("filing_diff_analysis"),
            upstream_errors=state.get("errors") or [],
            source_filings=source_filings,
            transcript_metadata=transcript_metadata,
            period_warnings=period_warnings,
        )
        client, fallback_client = _resolve_llm_with_fallback(llm, stage="synthesis")
        memo = _invoke_structured(
            client,
            InvestmentMemo,
            messages,
            fallback_llm=fallback_client,
            cancel_event=cancel_event,
        )
        _check_cancelled(cancel_event)
        memo = _apply_memo_safeguards(
            memo, thesis_text, source_filings, compared_filings, transcript_metadata
        )
        result: dict[str, Any] = {
            "thesis_text": thesis_text,
            "final_memo": memo,
        }
        if new_audit_warnings:
            result["audit_trail"] = new_audit_warnings
        return result
    except ResearchCancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        return _node_error("thesis_synthesis_node", ticker, exc, final_memo=None)


# ---------------------------------------------------------------------------
# Graph Assembly & Pipeline Execution
# ---------------------------------------------------------------------------


def build_research_graph(
    llm: Any | None = None,
    *,
    cancel_event: threading.Event | None = None,
):
    """Build and compile the 5-node parallel fan-out / barrier fan-in LangGraph.

    Wires three parallel branches from ``START``:
      1. ``financial_analysis_node -> compute_financials_node``
      2. ``transcript_analysis_node``
      3. ``filing_diff_node``
    converging via a single barrier edge into ``thesis_synthesis_node``. Explicit
    node names are required alongside ``functools.partial`` callables.
    """
    builder = StateGraph(ResearchState)

    builder.add_node(
        "financial_analysis_node",
        partial(_financial_analysis_node, llm=llm, cancel_event=cancel_event),
    )
    builder.add_node(
        "compute_financials_node",
        compute_financials_node
        if cancel_event is None
        else partial(_compute_node, cancel_event=cancel_event),
    )
    builder.add_node(
        "transcript_analysis_node",
        partial(_transcript_analysis_node, llm=llm, cancel_event=cancel_event),
    )
    builder.add_node(
        "filing_diff_node",
        partial(_filing_diff_node, llm=llm, cancel_event=cancel_event),
    )
    builder.add_node(
        "thesis_synthesis_node",
        partial(_thesis_synthesis_node, llm=llm, cancel_event=cancel_event),
    )

    # Fan-out from START into three parallel branches
    builder.add_edge(START, "financial_analysis_node")
    builder.add_edge("financial_analysis_node", "compute_financials_node")
    builder.add_edge(START, "transcript_analysis_node")
    builder.add_edge(START, "filing_diff_node")

    # Barrier fan-in: thesis_synthesis_node runs once after all three branches finish
    builder.add_edge(
        ["compute_financials_node", "transcript_analysis_node", "filing_diff_node"],
        "thesis_synthesis_node",
    )
    builder.add_edge("thesis_synthesis_node", END)

    return builder.compile()


def _merge_state_update(
    accumulated: dict[str, Any],
    update: Mapping[str, Any],
) -> None:
    """Merge a LangGraph ``stream_mode='updates'`` node payload into ``ResearchState``."""
    for key, value in update.items():
        if key in _APPEND_LIST_STATE_KEYS:
            existing = list(accumulated.get(key) or [])
            addition = list(value or [])
            accumulated[key] = [*existing, *addition]
        else:
            accumulated[key] = value


def _make_initial_state(
    *,
    ticker: str,
    thesis_text: str,
    transcript_text: str,
    filing_diff_text: str = "",
    footnote_topics: list[str] | None,
    extra_footnote_keywords: dict[str, list[str]] | None,
    financial_overrides: dict[str, Any] | None,
    compared_filings: list[FilingAuditRecord] | None = None,
    transcript_metadata: TranscriptAuditRecord | None = None,
    preloaded_packet: dict[str, Any] | None = None,
    halted_reason: str | None = None,
    audit_trail: list[str] | None = None,
) -> ResearchState:
    """Build a baseline ``ResearchState`` dictionary for graph initialization or early halt."""
    state: dict[str, Any] = {
        "ticker": ticker,
        "thesis_text": thesis_text,
        "transcript_text": transcript_text,
        "filing_diff_text": filing_diff_text,
        "footnote_topics": footnote_topics,
        "extra_footnote_keywords": extra_footnote_keywords,
        "financial_overrides": financial_overrides,
        "financials": None,
        "transcript_analysis": None,
        "filing_diff_analysis": None,
        "final_memo": None,
        "source_filings": [],
        "compared_filings": compared_filings if compared_filings is not None else [],
        "transcript_metadata": transcript_metadata,
        "audit_trail": audit_trail if audit_trail is not None else [],
        "errors": [],
    }
    if halted_reason is not None:
        state["halted_reason"] = halted_reason
    if preloaded_packet is not None:
        state["preloaded_edgar_packet"] = preloaded_packet
    return cast(ResearchState, state)


def _extract_period_hints(
    preloaded_packet: Mapping[str, Any] | None,
) -> tuple[str | None, list[str] | None]:
    """Derive primary and fallback quarter hints from a preloaded SEC EDGAR packet."""
    if not isinstance(preloaded_packet, Mapping):
        return None, None

    fiscal_q = preloaded_packet.get("fiscal_quarter")
    report_period = preloaded_packet.get("period_of_report")
    resolved_period = (
        str(fiscal_q).strip()
        if fiscal_q
        else (str(report_period).strip() if report_period else None)
    )
    alternate_periods = (
        [str(report_period).strip()]
        if report_period and str(report_period).strip() and str(report_period).strip() != resolved_period
        else None
    )
    return resolved_period, alternate_periods


def _compute_progress_update(
    node_name: str,
    node_update: Any,
    last_pct: int,
) -> tuple[int, str]:
    """Calculate monotonic ``(percent, status_message)`` after a streamed node finishes."""
    node_errors = (
        list(node_update.get("errors") or [])
        if isinstance(node_update, Mapping)
        else []
    )
    if node_name == "thesis_synthesis_node":
        next_pct = 100
        message = NODE_PROGRESS[node_name][1]
    elif node_name in _NODE_PROGRESS_WEIGHTS:
        next_pct = min(99, max(last_pct, last_pct + _NODE_PROGRESS_WEIGHTS[node_name]))
        message = NODE_PROGRESS[node_name][1]
        if (
            node_name == "transcript_analysis_node"
            and isinstance(node_update, Mapping)
            and node_update.get("transcript_analysis") is None
            and not node_errors
        ):
            message = "Skipped earnings transcript analysis (no transcript provided)"
        elif (
            node_name == "filing_diff_node"
            and isinstance(node_update, Mapping)
            and node_update.get("filing_diff_analysis") is None
            and not node_errors
        ):
            message = "Skipped SEC filing redline analysis (no material diffs available)"
    elif node_name in NODE_PROGRESS:
        target_pct, message = NODE_PROGRESS[node_name]
        next_pct = max(last_pct, target_pct)
    else:
        next_pct = last_pct
        message = f"Completed {node_name}"

    if node_errors:
        message = f"{node_name} finished with errors: {'; '.join(str(e) for e in node_errors)}"
    return next_pct, message


# TODO: Replace static stage weights with dynamic active-node step count,
# custom stream sub-steps, and empirical node runtime weighting.
def run_research(
    ticker: str,
    thesis_text: str | None = None,
    financial_overrides: dict[str, Any] | None = None,
    *,
    transcript_text: str | None = None,
    transcript_path: str | Path | None = None,
    transcript_provider: str | TranscriptProvider | None = None,
    transcript_source: str | None = None,
    transcript_reference: str | None = None,
    thesis_path: str | Path | None = None,
    footnote_topics: Sequence[str] | None = None,
    extra_footnote_keywords: Mapping[str, Sequence[str]] | None = None,
    on_progress: Callable[[int, str], None] | None = None,
    show_progress: bool = False,
    cancel_event: threading.Event | None = None,
    preloaded_edgar_packet: Mapping[str, Any] | None = None,
    llm: Any | None = None,
) -> ResearchState:
    """Execute the multi-agent research pipeline for ``ticker`` and return final state.

    Preloads live SEC EDGAR filings (checking for pending 10-Q/10-K releases early
    to avoid wasted transcript/LLM work), resolves transcripts with quarter hints,
    and runs the compiled LangGraph via ``invoke`` or streaming ``updates`` when
    progress reporting is active.
    """
    _check_cancelled(cancel_event)
    normalized_ticker = ticker.strip().upper()

    progress_cb = on_progress
    if progress_cb is None and show_progress:
        def _default_printer(pct: int, message: str) -> None:
            """Print progress updates to stdout when ``show_progress=True``."""
            print(f"[{pct}%] {message}", flush=True)

        progress_cb = _default_printer

    last_pct = 0
    if progress_cb is not None:
        last_pct = 5
        progress_cb(last_pct, f"Starting research pipeline for {normalized_ticker}...")

    resolved_thesis = (thesis_text or "").strip()
    if not resolved_thesis and thesis_path is not None:
        resolved_thesis = read_transcript_file(thesis_path)

    normalized_topics = list(footnote_topics) if footnote_topics is not None else None
    normalized_extra_kw = (
        {str(k): list(v) for k, v in extra_footnote_keywords.items()}
        if extra_footnote_keywords is not None
        else None
    )

    preloaded_packet: dict[str, Any] | None = (
        dict(preloaded_edgar_packet) if preloaded_edgar_packet is not None else None
    )
    if preloaded_packet is None and not has_local_fixture(normalized_ticker):
        _check_cancelled(cancel_event)
        try:
            preloaded_packet = load_live_edgar_packet(
                normalized_ticker,
                footnote_topics=normalized_topics,
                extra_footnote_keywords=normalized_extra_kw,
            )
        except PendingPeriodicFilingError as exc:
            warning_msg = str(exc)
            if progress_cb is not None:
                progress_cb(
                    100,
                    f"Halted run for {normalized_ticker}: waiting for 10-Q/10-K filing",
                )
            return _make_initial_state(
                ticker=normalized_ticker,
                thesis_text=resolved_thesis,
                transcript_text="",
                footnote_topics=normalized_topics,
                extra_footnote_keywords=normalized_extra_kw,
                financial_overrides=financial_overrides,
                halted_reason=warning_msg,
                audit_trail=[f"[WARNING] {warning_msg}"],
            )
        except ResearchCancelledError:
            raise
        except Exception:  # noqa: BLE001
            # Let financial_analysis_node surface unexpected ingestion errors normally.
            preloaded_packet = None

    _check_cancelled(cancel_event)

    resolved_period, alternate_periods = _extract_period_hints(preloaded_packet)
    resolved_transcript, transcript_metadata = load_transcript_with_metadata(
        normalized_ticker,
        transcript_text=transcript_text,
        transcript_path=transcript_path,
        period=resolved_period,
        alternate_periods=alternate_periods,
        provider=transcript_provider,
        transcript_source=transcript_source,
        transcript_reference=transcript_reference,
    )
    _check_cancelled(cancel_event)

    resolved_filing_diff = (
        read_optional_filing_diff(normalized_ticker)
        if has_local_fixture(normalized_ticker)
        else (
            str(preloaded_packet.get("filing_diff_text") or "").strip()
            if isinstance(preloaded_packet, Mapping)
            else ""
        )
    )
    resolved_compared_filings = (
        [
            FilingAuditRecord.model_validate(rec)
            for rec in (preloaded_packet.get("compared_source_filings") or [])
        ]
        if isinstance(preloaded_packet, Mapping)
        else []
    )

    graph = build_research_graph(llm=llm, cancel_event=cancel_event)
    initial_state = _make_initial_state(
        ticker=normalized_ticker,
        thesis_text=resolved_thesis,
        transcript_text=resolved_transcript,
        filing_diff_text=resolved_filing_diff,
        footnote_topics=normalized_topics,
        extra_footnote_keywords=normalized_extra_kw,
        financial_overrides=financial_overrides,
        compared_filings=resolved_compared_filings,
        transcript_metadata=transcript_metadata,
        preloaded_packet=preloaded_packet,
    )

    if progress_cb is None:
        return graph.invoke(initial_state)

    last_pct = 20
    progress_cb(last_pct, f"Loaded research inputs for {normalized_ticker}")

    accumulated_state: dict[str, Any] = dict(initial_state)
    for chunk in graph.stream(initial_state, stream_mode="updates"):
        _check_cancelled(cancel_event)
        if not isinstance(chunk, Mapping):
            continue
        for node_name, node_update in chunk.items():
            if isinstance(node_update, Mapping):
                _merge_state_update(accumulated_state, node_update)

            last_pct, message = _compute_progress_update(node_name, node_update, last_pct)
            _check_cancelled(cancel_event)
            progress_cb(last_pct, message)

    _check_cancelled(cancel_event)
    return cast(ResearchState, accumulated_state)
