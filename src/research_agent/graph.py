"""Multi-agent LangGraph research pipeline with parallel fan-out and barrier fan-in."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from research_agent.compute_financials import compute_financials_node
from research_agent.edgar_loader import load_live_edgar_packet
from research_agent.schemas import (
    FilingAuditRecord,
    InvestmentMemo,
    NormalizedFinancials,
    ResearchState,
    TranscriptAnalysis,
    derive_overall_thesis_status,
)
from research_agent.skill_loader import get_skill_prompt
from research_agent.tools import (
    fetch_financial_documents,
    fetch_investment_thesis,
    has_local_fixture,
)
from research_agent.transcript_loader import load_transcript, read_transcript_file

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL_NAME = "google/gemini-4-hydrogen"

NODE_PROGRESS: dict[str, tuple[int, str]] = {
    "financial_analysis_node": (50, "Completed SEC filing & non-GAAP financial analysis"),
    "compute_financials_node": (65, "Verified deterministic EBIT/FCF math & financial overrides"),
    "transcript_analysis_node": (85, "Completed earnings call transcript analysis"),
    "thesis_synthesis_node": (100, "Synthesized final investment research memo"),
}

_NODE_PROGRESS_WEIGHTS: dict[str, int] = {
    "financial_analysis_node": 30,
    "compute_financials_node": 15,
    "transcript_analysis_node": 20,
}

_APPEND_LIST_STATE_KEYS: frozenset[str] = frozenset({"errors", "audit_trail"})

_SCHEMA_REJECTION_MARKERS: tuple[str, ...] = (
    "additionalproperties",
    "additional_properties",
    "json_schema",
    "response_format",
    "strict",
    "structured_output",
    "schema",
    "function_calling",
    "tool_choice",
    "unsupported",
)


def _get_llm(
    model: str | None = None,
    temperature: float = 0.0,
) -> ChatOpenAI:
    """Create a configured ``ChatOpenAI`` client from environment variables."""
    load_dotenv()
    resolved_model = model or os.getenv("DEFAULT_MODEL") or DEFAULT_MODEL_NAME
    api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENROUTER_BASE_URL") or (
        DEFAULT_OPENROUTER_BASE_URL if os.getenv("OPENROUTER_API_KEY") else None
    )

    kwargs: dict[str, Any] = {
        "model": resolved_model,
        "temperature": temperature,
    }
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url

    return ChatOpenAI(**kwargs)


def _is_schema_rejection_error(exc: Exception) -> bool:
    """Return True if an LLM error looks like strict JSON schema rejection."""
    if getattr(exc, "status_code", None) == 400:
        return True
    message = str(exc).lower()
    return any(marker in message for marker in _SCHEMA_REJECTION_MARKERS)


def _extract_json_payload(raw_response: Any) -> str:
    """Extract a JSON object string from an LLM message or raw string."""
    content = getattr(raw_response, "content", raw_response)
    if isinstance(content, list):
        text_parts = [
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ]
        text = "\n".join(text_parts)
    else:
        text = str(content)

    text = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()

    start_idx = text.find("{")
    end_idx = text.rfind("}")
    if start_idx != -1 and end_idx > start_idx:
        return text[start_idx : end_idx + 1]
    return text


def _validate_structured_result[TModel: BaseModel](result: Any, schema: type[TModel]) -> TModel:
    """Coerce dict or Pydantic result into ``schema``."""
    if isinstance(result, schema):
        return result
    return schema.model_validate(result)


def _invoke_structured[TModel: BaseModel](
    llm: Any, schema: type[TModel], messages: list[Any]
) -> TModel:
    """Invoke an LLM for structured output with fallback for strict schema rejections."""
    try:
        structured_llm = llm.with_structured_output(schema)
        result = structured_llm.invoke(messages)
        return _validate_structured_result(result, schema)
    except Exception as primary_exc:
        if not _is_schema_rejection_error(primary_exc):
            raise

        try:
            fallback_llm = llm.with_structured_output(schema, method="function_calling")
            result = fallback_llm.invoke(messages)
            return _validate_structured_result(result, schema)
        except Exception as secondary_exc:
            if not isinstance(secondary_exc, TypeError) and not _is_schema_rejection_error(
                secondary_exc
            ):
                raise

            schema_json = json.dumps(schema.model_json_schema(), indent=2)
            json_messages = [
                *messages,
                HumanMessage(
                    content=(
                        "Respond ONLY with a single valid JSON object matching this exact "
                        f"JSON Schema (no markdown commentary):\n{schema_json}"
                    )
                ),
            ]
            raw_response = llm.invoke(json_messages)
            payload = _extract_json_payload(raw_response)
            return schema.model_validate_json(payload)


def _resolve_llm(llm: Any | None) -> Any:
    """Return an injected LLM or instantiate the default configured client."""
    return llm if llm is not None else _get_llm()


def _make_financial_analysis_node(llm: Any | None = None):
    """Build the financial analysis LangGraph node."""

    def financial_analysis_node(state: ResearchState) -> dict[str, Any]:
        ticker = state["ticker"].strip().upper()
        try:
            skill_prompt = get_skill_prompt("non-gaap-adjustments")
            source_filings: list[FilingAuditRecord] = []
            audit_entries: list[str] = []

            if has_local_fixture(ticker):
                documents_text = fetch_financial_documents.invoke({"ticker": ticker})
                audit_entries.append(
                    f"Ingested local fixture financial documents for '{ticker}'."
                )
            else:
                packet = load_live_edgar_packet(
                    ticker,
                    footnote_topics=state.get("footnote_topics"),
                    extra_footnote_keywords=state.get("extra_footnote_keywords"),
                )
                documents_text = packet["filing_text"]
                raw_records = packet.get("source_filings") or []
                source_filings = [FilingAuditRecord.model_validate(r) for r in raw_records]
                for rec in source_filings:
                    audit_entries.append(
                        f"Ingested SEC {rec.form} (filed {rec.filing_date or 'Unknown'}, "
                        f"period {rec.period_of_report or 'N/A'}, "
                        f"accession {rec.accession_number or 'N/A'}): "
                        f"{rec.description or 'SEC filing'}"
                    )

            system_msg = SystemMessage(
                content=(
                    f"{skill_prompt}\n\n"
                    "You are executing the Financial Normalization step of an institutional "
                    "equity research workflow. Reconcile GAAP figures against management "
                    "non-GAAP claims across all available sources (SEC 10-Q/10-K filings, "
                    "earnings press releases, and IR presentations when present). "
                    "Include key quantitative metrics in `extra_metrics` such as "
                    "`revenue_millions`, `dso_days`, `prior_dso_days`, `ar_yoy_pct`, "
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
            client = _resolve_llm(llm)
            financials = _invoke_structured(client, NormalizedFinancials, [system_msg, human_msg])
            return {
                "financials": financials,
                "source_filings": source_filings,
                "audit_trail": audit_entries,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "financials": None,
                "source_filings": [],
                "errors": [f"financial_analysis_node failed for '{ticker}': {exc}"],
            }

    return financial_analysis_node


def _make_transcript_analysis_node(llm: Any | None = None):
    """Build the transcript red-flag analysis LangGraph node."""

    def transcript_analysis_node(state: ResearchState) -> dict[str, Any]:
        ticker = state["ticker"].strip().upper()
        try:
            raw_transcript = state.get("transcript_text")
            if raw_transcript is None:
                transcript_text = load_transcript(ticker)
            else:
                transcript_text = raw_transcript.strip()

            if not transcript_text:
                return {"transcript_analysis": None}

            skill_prompt = get_skill_prompt("earnings-red-flags")

            system_msg = SystemMessage(
                content=(
                    f"{skill_prompt}\n\n"
                    "You are executing the Earnings Transcript Red-Flag step of an "
                    "institutional equity research workflow. Extract verbatim quotes, "
                    "speaker attributions, hedging/evasive Q&A signals, and unanswered "
                    "analyst questions."
                )
            )
            human_msg = HumanMessage(
                content=(
                    f"Analyze the earnings call transcript below for ticker '{ticker}' and "
                    "produce the structured TranscriptAnalysis output.\n\n"
                    f"{transcript_text}"
                )
            )
            client = _resolve_llm(llm)
            analysis = _invoke_structured(client, TranscriptAnalysis, [system_msg, human_msg])
            return {"transcript_analysis": analysis}
        except Exception as exc:  # noqa: BLE001
            return {
                "transcript_analysis": None,
                "errors": [f"transcript_analysis_node failed for '{ticker}': {exc}"],
            }

    return transcript_analysis_node


def _make_thesis_synthesis_node(llm: Any | None = None):
    """Build the final thesis pressure-test synthesis LangGraph node."""

    def thesis_synthesis_node(state: ResearchState) -> dict[str, Any]:
        ticker = state["ticker"].strip().upper()
        try:
            skill_prompt = get_skill_prompt("thesis-pressure-test")
            thesis_text = (state.get("thesis_text") or "").strip()
            if not thesis_text and has_local_fixture(ticker):
                thesis_text = fetch_investment_thesis.invoke({"ticker": ticker})

            financials = state.get("financials")
            transcript_analysis = state.get("transcript_analysis")
            upstream_errors = state.get("errors") or []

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
            errors_block = (
                "\n".join(f"- {err}" for err in upstream_errors)
                if upstream_errors
                else "None"
            )

            if thesis_text:
                mode_instruction = (
                    "OPERATING MODE: THESIS MODE. Decompose the investment thesis into "
                    "falsifiable pillars, grade each pillar ('INTACT', 'AT-RISK', or 'BROKEN') "
                    "against the verified house-normalized financials and transcript signals, "
                    "and roll up overall_thesis_status."
                )
                thesis_section = thesis_text
            else:
                mode_instruction = (
                    "OPERATING MODE: QUARTERLY TAKEAWAY MODE (no thesis provided). "
                    "You MUST set `pillar_verdicts = []` and `overall_thesis_status = "
                    "\"UNSPECIFIED\"`. Do NOT fabricate or infer thesis pillars. Instead, "
                    "synthesize the quarter's primary fundamental, accounting-quality, and "
                    "management-commentary takeaways into `executive_summary`, "
                    "`key_financial_takeaways` (5-7 concrete, citation-backed bullets covering "
                    "GAAP vs. House EBIT/FCF bridges, ASC 350-40/SBC/restructuring impacts, "
                    "gross margin & RPO/working-capital trends, and transcript tone/guidance/"
                    "evasive Q&A signals if present), and `recommended_follow_up_questions`."
                )
                thesis_section = (
                    "NOT PROVIDED — operating in Quarterly Takeaway Mode "
                    "(set pillar_verdicts=[] and overall_thesis_status='UNSPECIFIED')."
                )

            source_filings = [
                FilingAuditRecord.model_validate(rec)
                for rec in (state.get("source_filings") or [])
            ]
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

            system_msg = SystemMessage(
                content=(
                    f"{skill_prompt}\n\n"
                    "You are executing the Thesis Synthesis step of an institutional equity "
                    f"research workflow.\n{mode_instruction}"
                )
            )
            human_msg = HumanMessage(
                content=(
                    f"Synthesize the InvestmentMemo for ticker '{ticker}'.\n\n"
                    f"### SEC Filing Provenance\n{provenance_block}\n\n"
                    f"### Investment Thesis\n{thesis_section}\n\n"
                    f"### Verified NormalizedFinancials\n{financials_json}\n\n"
                    f"### TranscriptAnalysis\n{transcript_json}\n\n"
                    f"### Upstream Pipeline Errors\n{errors_block}"
                )
            )
            client = _resolve_llm(llm)
            memo = _invoke_structured(client, InvestmentMemo, [system_msg, human_msg])
            memo_updates: dict[str, Any] = {"source_filings": source_filings}
            if not thesis_text:
                memo_updates["pillar_verdicts"] = []
                memo_updates["overall_thesis_status"] = "UNSPECIFIED"
            elif memo.pillar_verdicts:
                memo_updates["overall_thesis_status"] = derive_overall_thesis_status(
                    memo.pillar_verdicts
                )
            memo = memo.model_copy(update=memo_updates)
            return {
                "thesis_text": thesis_text,
                "final_memo": memo,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "final_memo": None,
                "errors": [f"thesis_synthesis_node failed for '{ticker}': {exc}"],
            }

    return thesis_synthesis_node


def build_research_graph(llm: Any | None = None):
    """Build and compile the 4-node parallel fan-out / barrier fan-in LangGraph."""
    builder = StateGraph(ResearchState)

    builder.add_node("financial_analysis_node", _make_financial_analysis_node(llm))
    builder.add_node("compute_financials_node", compute_financials_node)
    builder.add_node("transcript_analysis_node", _make_transcript_analysis_node(llm))
    builder.add_node("thesis_synthesis_node", _make_thesis_synthesis_node(llm))

    # Fan-out from START into two parallel branches
    builder.add_edge(START, "financial_analysis_node")
    builder.add_edge("financial_analysis_node", "compute_financials_node")
    builder.add_edge(START, "transcript_analysis_node")

    # Barrier fan-in: thesis_synthesis_node runs once after both branches finish
    builder.add_edge(
        ["compute_financials_node", "transcript_analysis_node"],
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

# TODO: Replace static stage weights with dynamic active-node step count,
# custom stream sub-steps, and empirical node runtime weighting.
def run_research(
    ticker: str,
    thesis_text: str | None = None,
    financial_overrides: dict[str, Any] | None = None,
    *,
    transcript_text: str | None = None,
    transcript_path: str | Path | None = None,
    thesis_path: str | Path | None = None,
    footnote_topics: Sequence[str] | None = None,
    extra_footnote_keywords: Mapping[str, Sequence[str]] | None = None,
    on_progress: Callable[[int, str], None] | None = None,
    show_progress: bool = False,
    llm: Any | None = None,
) -> ResearchState:
    """Execute the multi-agent research graph for ``ticker`` and return final state."""
    normalized_ticker = ticker.strip().upper()

    progress_cb = on_progress
    if progress_cb is None and show_progress:
        def _default_printer(pct: int, message: str) -> None:
            print(f"[{pct}%] {message}", flush=True)

        progress_cb = _default_printer

    last_pct = 0
    if progress_cb is not None:
        last_pct = 5
        progress_cb(last_pct, f"Starting research pipeline for {normalized_ticker}...")

    resolved_thesis = (thesis_text or "").strip()
    if not resolved_thesis and thesis_path is not None:
        resolved_thesis = read_transcript_file(thesis_path)

    resolved_transcript = load_transcript(
        normalized_ticker,
        transcript_text=transcript_text,
        transcript_path=transcript_path,
    )

    graph = build_research_graph(llm=llm)
    initial_state: ResearchState = {
        "ticker": normalized_ticker,
        "thesis_text": resolved_thesis,
        "transcript_text": resolved_transcript,
        "footnote_topics": list(footnote_topics) if footnote_topics is not None else None,
        "extra_footnote_keywords": (
            {str(k): list(v) for k, v in extra_footnote_keywords.items()}
            if extra_footnote_keywords is not None
            else None
        ),
        "financial_overrides": financial_overrides,
        "financials": None,
        "transcript_analysis": None,
        "final_memo": None,
        "source_filings": [],
        "audit_trail": [],
        "errors": [],
    }

    if progress_cb is None:
        return graph.invoke(initial_state)

    last_pct = 20
    progress_cb(last_pct, f"Loaded research inputs for {normalized_ticker}")

    accumulated_state: dict[str, Any] = dict(initial_state)
    for chunk in graph.stream(initial_state, stream_mode="updates"):
        if not isinstance(chunk, Mapping):
            continue
        for node_name, node_update in chunk.items():
            if isinstance(node_update, Mapping):
                _merge_state_update(accumulated_state, node_update)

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
                    and not node_update.get("errors")
                ):
                    message = "Skipped earnings transcript analysis (no transcript provided)"
            elif node_name in NODE_PROGRESS:
                target_pct, message = NODE_PROGRESS[node_name]
                next_pct = max(last_pct, target_pct)
            else:
                next_pct = last_pct
                message = f"Completed {node_name}"

            last_pct = next_pct
            progress_cb(next_pct, message)

    return cast(ResearchState, accumulated_state)
