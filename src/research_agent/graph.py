"""Multi-agent LangGraph research pipeline with parallel fan-out and barrier fan-in."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from research_agent.compute_financials import compute_financials_node
from research_agent.edgar_loader import (
    PendingPeriodicFilingError,
    load_live_edgar_packet,
)
from research_agent.schemas import (
    FilingAuditRecord,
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
)
from research_agent.transcript_loader import (
    TranscriptProvider,
    extract_transcript_period_and_date,
    load_transcript_with_metadata,
    read_transcript_file,
)

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL_NAME = "google/gemini-4-hydrogen"
DEFAULT_FALLBACK_MODEL_NAME = "google/gemini-2.5-flash"
DEFAULT_MAX_TRANSCRIPT_CHARS = 36_000
DEFAULT_COMPACT_TRANSCRIPT_CHARS = 18_000
DEFAULT_LLM_MAX_TOKENS = 8_192
DEFAULT_LLM_MAX_TOKENS_CAP = 32_768

VALID_REASONING_EFFORTS: frozenset[str] = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
)
DEFAULT_STAGE_REASONING_EFFORT: dict[str, str] = {
    "financial": "low",
    "transcript": "low",
    "synthesis": "medium",
}
_STAGE_REASONING_ENV_VARS: dict[str, str] = {
    "financial": "LLM_FINANCIAL_REASONING_EFFORT",
    "transcript": "LLM_TRANSCRIPT_REASONING_EFFORT",
    "synthesis": "LLM_SYNTHESIS_REASONING_EFFORT",
}

logger = logging.getLogger(__name__)


class ResearchCancelledError(Exception):
    """Raised when an active research run is aborted by user request."""


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    """Raise ``ResearchCancelledError`` if ``cancel_event`` has been signalled."""
    if cancel_event is not None and cancel_event.is_set():
        raise ResearchCancelledError("Research run aborted by user.")

_QA_HEADING_RE = re.compile(
    r"(?im)^(?:#+\s*)?(?:question[- ]and[- ]answer|questions\s+and\s+answers|q\s*&\s*a)\b"
)

_TOKEN_LIMIT_MARKERS: tuple[str, ...] = (
    "length limit",
    "token limit",
    "maximum context length",
    "context_length_exceeded",
    "max_tokens",
    "too many tokens",
    "finish_reason='length'",
    'finish_reason="length"',
)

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


def resolve_reasoning_effort(
    stage: str | None = None,
    *,
    reasoning_effort: str | None = None,
) -> str | None:
    """Resolve and validate the configured OpenRouter/OpenAI reasoning effort.

    Precedence order:
      1. Explicit ``reasoning_effort`` argument
      2. Stage-specific env var (e.g. ``LLM_SYNTHESIS_REASONING_EFFORT``)
      3. Global env var (``LLM_REASONING_EFFORT``)
      4. Stage-specific default (e.g. ``DEFAULT_STAGE_REASONING_EFFORT``)
    """
    stage_env_var = _STAGE_REASONING_ENV_VARS.get(stage) if stage else None
    stage_default = DEFAULT_STAGE_REASONING_EFFORT.get(stage) if stage else None

    # Priority cascade: first non-empty value wins
    raw = (
        reasoning_effort
        or (os.getenv(stage_env_var) if stage_env_var else None)
        or os.getenv("LLM_REASONING_EFFORT")
        or stage_default
    )

    if not raw or not raw.strip():
        return None

    normalized = raw.strip().lower()
    if normalized in {"default", "unset", "auto"}:
        return None

    if normalized not in VALID_REASONING_EFFORTS:
        valid = ", ".join(sorted(VALID_REASONING_EFFORTS))
        raise ValueError(
            f"Invalid reasoning effort '{raw}'. Choose one of: {valid} (or 'default')."
        )

    return normalized


def resolve_fallback_model(
    *,
    primary_model: str | None = None,
    is_openrouter: bool = True,
) -> str | None:
    """Resolve optional fallback model slug used when the primary model/BYOK fails."""
    explicit = os.getenv("FALLBACK_MODEL") or os.getenv("LLM_FALLBACK_MODEL")
    if explicit is not None:
        cleaned = explicit.strip()
        if not cleaned or cleaned.lower() in {"none", "off", "false", "disabled"}:
            return None
        candidate: str | None = cleaned
    else:
        candidate = DEFAULT_FALLBACK_MODEL_NAME if is_openrouter else None

    if candidate and primary_model and candidate.lower() == primary_model.strip().lower():
        return None
    return candidate


def _get_llm(
    model: str | None = None,
    temperature: float = 0.0,
    *,
    stage: str | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
) -> ChatOpenAI:
    """Create a configured ``ChatOpenAI`` client from environment variables."""
    load_dotenv()
    resolved_model = model or os.getenv("DEFAULT_MODEL") or DEFAULT_MODEL_NAME
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    api_key = openrouter_key or os.getenv("OPENAI_API_KEY")

    # If OpenRouter is being used, default to OpenRouter's URL unless overridden
    base_url = os.getenv("OPENROUTER_BASE_URL") or (DEFAULT_OPENROUTER_BASE_URL if openrouter_key else None)
    resolved_max_tokens = (
        max_tokens
        if max_tokens is not None
        else int(os.getenv("LLM_MAX_TOKENS", str(DEFAULT_LLM_MAX_TOKENS)))
    )
    resolved_effort = resolve_reasoning_effort(stage, reasoning_effort=reasoning_effort)

    kwargs: dict[str, Any] = {
        "model": resolved_model,
        "temperature": temperature,
        "timeout": float(os.getenv("LLM_TIMEOUT_SECONDS", "90")),
        "max_retries": int(os.getenv("LLM_MAX_RETRIES", "1")),
        "max_tokens": resolved_max_tokens,
    }
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url
    if resolved_effort is not None:
        if base_url and "openrouter" in base_url.lower():
            kwargs["extra_body"] = {"reasoning": {"effort": resolved_effort}}
        else:
            kwargs["reasoning_effort"] = resolved_effort

    return ChatOpenAI(**kwargs)


def _is_token_limit_error(exc: Exception) -> bool:
    """Return True if an LLM failure was caused by input/output token limits."""
    exc_name = type(exc).__name__.lower()
    if "length" in exc_name and ("finish" in exc_name or "token" in exc_name):
        return True
    message = str(exc).lower()
    return any(marker in message for marker in _TOKEN_LIMIT_MARKERS)


def _prepare_transcript_for_analysis(
    transcript_text: str,
    max_chars: int = DEFAULT_MAX_TRANSCRIPT_CHARS,
) -> str:
    """Condense oversized transcripts while preserving header, prepared highlights, and Q&A."""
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
        if len(qa) <= qa_budget:
            qa_slice = qa
            prep_budget = budget - len(qa_slice)
        else:
            prep_budget = budget - qa_budget
            qa_slice = qa[:qa_budget].rsplit("\n", 1)[0].strip() or qa[:qa_budget]
        prep_slice = (
            prepared
            if len(prepared) <= prep_budget
            else (prepared[:prep_budget].rsplit("\n", 1)[0].strip() or prepared[:prep_budget])
        )
        return f"{header}\n\n{prep_slice}{marker}{qa_slice}".strip()

    prep_budget = int(budget * 0.35)
    tail_budget = budget - prep_budget
    prep_slice = body[:prep_budget].rsplit("\n", 1)[0].strip() or body[:prep_budget]
    tail_raw = body[-tail_budget:]
    tail_slice = tail_raw.split("\n", 1)[1].strip() if "\n" in tail_raw else tail_raw
    return f"{header}\n\n{prep_slice}{marker}{tail_slice}".strip()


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


def _invoke_structured_once[TModel: BaseModel](
    llm: Any,
    schema: type[TModel],
    messages: list[Any],
    *,
    cancel_event: threading.Event | None = None,
) -> TModel:
    """Invoke an LLM for structured output with fallback for strict schema rejections."""
    _check_cancelled(cancel_event)
    try:
        structured_llm = llm.with_structured_output(schema)
        result = structured_llm.invoke(messages)
        _check_cancelled(cancel_event)
        return _validate_structured_result(result, schema)
    except ResearchCancelledError:
        raise
    except Exception as primary_exc:
        if not _is_schema_rejection_error(primary_exc):
            raise
        _check_cancelled(cancel_event)
        logger.warning(
            "%s primary structured output rejected schema (%s); retrying with "
            "method='function_calling'.",
            schema.__name__,
            primary_exc,
        )

        try:
            fallback_llm = llm.with_structured_output(schema, method="function_calling")
            result = fallback_llm.invoke(messages)
            _check_cancelled(cancel_event)
            return _validate_structured_result(result, schema)
        except ResearchCancelledError:
            raise
        except Exception as secondary_exc:
            if not isinstance(secondary_exc, TypeError) and not _is_schema_rejection_error(
                secondary_exc
            ):
                raise
            _check_cancelled(cancel_event)
            logger.warning(
                "%s function_calling fallback failed (%s); retrying with raw JSON schema prompt.",
                schema.__name__,
                secondary_exc,
            )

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
            _check_cancelled(cancel_event)
            payload = _extract_json_payload(raw_response)
            return schema.model_validate_json(payload)


def _with_bumped_max_tokens(
    client: Any,
    *,
    cap: int | None = None,
) -> tuple[Any, int | None]:
    """Return ``(updated_client, new_max_tokens)`` if ``client`` supports bumping ``max_tokens``."""
    max_cap = (
        cap
        if cap is not None
        else int(os.getenv("LLM_MAX_TOKENS_CAP", str(DEFAULT_LLM_MAX_TOKENS_CAP)))
    )
    current = getattr(client, "max_tokens", None)
    if not isinstance(current, int) or isinstance(current, bool) or current <= 0:
        return client, None
    effective_cap = max(max_cap, current)
    bumped = min(effective_cap, max(int(current * 1.3), current + 5000))
    if bumped <= current:
        return client, None
    if hasattr(client, "model_copy"):
        return client.model_copy(update={"max_tokens": bumped}), bumped
    if hasattr(client, "bind"):
        return client.bind(max_tokens=bumped), bumped
    return client, None


def _invoke_with_token_retry[TModel: BaseModel](
    llm: Any,
    schema: type[TModel],
    messages: list[Any],
    *,
    retry_on_token_limit: bool = True,
    max_token_limit_retries: int = 2,
    cancel_event: threading.Event | None = None,
) -> TModel:
    """Invoke structured output and retry with bumped ``max_tokens`` on token limits."""
    current_client = llm
    attempts = 0
    while True:
        _check_cancelled(cancel_event)
        try:
            return _invoke_structured_once(
                current_client,
                schema,
                messages,
                cancel_event=cancel_event,
            )
        except ResearchCancelledError:
            raise
        except Exception as exc:
            if not _is_token_limit_error(exc):
                raise
            _check_cancelled(cancel_event)
            if not retry_on_token_limit or attempts >= max_token_limit_retries:
                logger.error(
                    "%s structured output exhausted token-limit retries (%d/%d): %s",
                    schema.__name__,
                    attempts,
                    max_token_limit_retries,
                    exc,
                )
                raise
            next_client, bumped = _with_bumped_max_tokens(current_client)
            if bumped is None:
                logger.error(
                    "%s structured output hit token limit and client cannot bump max_tokens: %s",
                    schema.__name__,
                    exc,
                )
                raise
            attempts += 1
            logger.warning(
                "%s structured output hit token limit; retrying with max_tokens=%d "
                "(attempt %d/%d).",
                schema.__name__,
                bumped,
                attempts,
                max_token_limit_retries,
            )
            current_client = next_client


def _client_model_label(client: Any, default: str = "primary") -> str:
    """Return a readable model identifier for logging."""
    model_name = getattr(client, "model_name", None) or getattr(client, "model", None)
    return str(model_name) if model_name else default


def _invoke_structured[TModel: BaseModel](
    llm: Any,
    schema: type[TModel],
    messages: list[Any],
    *,
    retry_on_token_limit: bool = True,
    max_token_limit_retries: int = 2,
    fallback_llm: Any | None = None,
    cancel_event: threading.Event | None = None,
) -> TModel:
    """Invoke structured output with token-limit retry and optional fallback model."""
    _check_cancelled(cancel_event)
    try:
        return _invoke_with_token_retry(
            llm,
            schema,
            messages,
            retry_on_token_limit=retry_on_token_limit,
            max_token_limit_retries=max_token_limit_retries,
            cancel_event=cancel_event,
        )
    except ResearchCancelledError:
        raise
    except Exception as primary_exc:
        if fallback_llm is None:
            raise
        if not retry_on_token_limit and _is_token_limit_error(primary_exc):
            # Allow caller (e.g., transcript_analysis_node) to condense oversized prompt first.
            raise
        _check_cancelled(cancel_event)
        logger.warning(
            "%s primary model '%s' failed (%s); falling back to '%s'.",
            schema.__name__,
            _client_model_label(llm),
            primary_exc,
            _client_model_label(fallback_llm, "fallback"),
        )
        return _invoke_with_token_retry(
            fallback_llm,
            schema,
            messages,
            retry_on_token_limit=True,
            max_token_limit_retries=max_token_limit_retries,
            cancel_event=cancel_event,
        )


def _resolve_llm(llm: Any | None, *, stage: str | None = None) -> Any:
    """Return an injected LLM or instantiate the default configured client."""
    return llm if llm is not None else _get_llm(stage=stage)


def _resolve_llm_with_fallback(
    llm: Any | None,
    *,
    stage: str | None = None,
) -> tuple[Any, Any | None]:
    """Return ``(primary_client, fallback_client)`` for a pipeline stage."""
    if llm is not None:
        return llm, getattr(llm, "fallback_llm", None)

    primary = _get_llm(stage=stage)
    base_url = (
        getattr(primary, "openai_api_base", None)
        or os.getenv("OPENROUTER_BASE_URL")
        or (DEFAULT_OPENROUTER_BASE_URL if os.getenv("OPENROUTER_API_KEY") else None)
    )
    is_openrouter = bool(base_url and "openrouter" in str(base_url).lower())
    primary_model = getattr(primary, "model_name", None) or getattr(primary, "model", None)
    fallback_model = resolve_fallback_model(
        primary_model=str(primary_model) if primary_model else None,
        is_openrouter=is_openrouter,
    )
    if not fallback_model:
        return primary, None
    return primary, _get_llm(model=fallback_model, stage=stage)


def _make_financial_analysis_node(
    llm: Any | None = None,
    *,
    cancel_event: threading.Event | None = None,
):
    """Build the financial analysis LangGraph node."""

    def financial_analysis_node(state: ResearchState) -> dict[str, Any]:
        ticker = state["ticker"].strip().upper()
        try:
            _check_cancelled(cancel_event)
            skill_prompt = get_skill_prompt("non-gaap-adjustments")
            source_filings: list[FilingAuditRecord] = []
            audit_entries: list[str] = []
            meta_note = ""

            if has_local_fixture(ticker):
                documents_text = fetch_financial_documents.invoke({"ticker": ticker})
                audit_entries.append(
                    f"Ingested local fixture financial documents for '{ticker}'."
                )
                meta_note = f" Filing provenance: source=local_fixture, ticker={ticker}."
            else:
                packet = state.get("preloaded_edgar_packet")
                if packet is None:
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
            client, fallback_client = _resolve_llm_with_fallback(llm, stage="financial")
            _check_cancelled(cancel_event)
            financials = _invoke_structured(
                client,
                NormalizedFinancials,
                [system_msg, human_msg],
                fallback_llm=fallback_client,
                cancel_event=cancel_event,
            )
            _check_cancelled(cancel_event)
            return {
                "financials": financials,
                "source_filings": source_filings,
                "preloaded_edgar_packet": None,
                "audit_trail": audit_entries,
            }
        except ResearchCancelledError:
            raise
        except PendingPeriodicFilingError as exc:
            msg = str(exc)
            logger.warning("%s", msg)
            return {
                "financials": None,
                "source_filings": [],
                "preloaded_edgar_packet": None,
                "halted_reason": msg,
                "audit_trail": [f"[WARNING] {msg}"],
            }
        except Exception as exc:  # noqa: BLE001
            err_msg = f"financial_analysis_node failed for '{ticker}': {exc}"
            logger.error("%s", err_msg)
            return {
                "financials": None,
                "source_filings": [],
                "preloaded_edgar_packet": None,
                "errors": [err_msg],
            }

    return financial_analysis_node


def _make_transcript_analysis_node(
    llm: Any | None = None,
    *,
    cancel_event: threading.Event | None = None,
):
    """Build the transcript red-flag analysis LangGraph node."""

    def transcript_analysis_node(state: ResearchState) -> dict[str, Any]:
        ticker = state["ticker"].strip().upper()
        try:
            _check_cancelled(cancel_event)
            raw_transcript = state.get("transcript_text")
            raw_meta = state.get("transcript_metadata")
            transcript_metadata = (
                TranscriptAuditRecord.model_validate(raw_meta)
                if raw_meta is not None
                else None
            )

            if raw_transcript is None:
                transcript_text, transcript_metadata = load_transcript_with_metadata(ticker)
            else:
                transcript_text = raw_transcript.strip()
                if transcript_text and transcript_metadata is None:
                    quarter, transcript_date = extract_transcript_period_and_date(transcript_text)
                    transcript_metadata = TranscriptAuditRecord(
                        source="inline",
                        quarter=quarter,
                        transcript_date=transcript_date,
                    )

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

            def _build_messages(text_chunk: str, *, strict_concise: bool) -> list[Any]:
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
                        "speaker attributions, hedging/evasive Q&A signals, and unanswered "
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

            try:
                _check_cancelled(cancel_event)
                analysis = _invoke_structured(
                    client,
                    TranscriptAnalysis,
                    _build_messages(budgeted_transcript, strict_concise=False),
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
                    _build_messages(compact_transcript, strict_concise=True),
                    fallback_llm=fallback_client,
                    cancel_event=cancel_event,
                )

            _check_cancelled(cancel_event)

            audit_entries: list[str] = []
            if transcript_metadata is not None:
                resolved_quarter = transcript_metadata.quarter or analysis.transcript_quarter
                resolved_date = transcript_metadata.transcript_date or analysis.transcript_date
                transcript_metadata = transcript_metadata.model_copy(
                    update={"quarter": resolved_quarter, "transcript_date": resolved_date}
                )
                analysis = analysis.model_copy(
                    update={
                        "transcript_quarter": resolved_quarter,
                        "transcript_date": resolved_date,
                    }
                )
                audit_entries.append(
                    f"Evaluated earnings transcript (source={transcript_metadata.source}, "
                    f"quarter={resolved_quarter or 'N/A'}, "
                    f"date={resolved_date or 'N/A'}, "
                    f"reference={transcript_metadata.reference or 'N/A'})."
                )

            return {
                "transcript_analysis": analysis,
                "transcript_metadata": transcript_metadata,
                "audit_trail": audit_entries,
            }
        except ResearchCancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            err_msg = f"transcript_analysis_node failed for '{ticker}': {exc}"
            logger.error("%s", err_msg)
            return {
                "transcript_analysis": None,
                "errors": [err_msg],
            }

    return transcript_analysis_node


def _make_thesis_synthesis_node(
    llm: Any | None = None,
    *,
    cancel_event: threading.Event | None = None,
):
    """Build the final thesis pressure-test synthesis LangGraph node."""

    def thesis_synthesis_node(state: ResearchState) -> dict[str, Any]:
        ticker = state["ticker"].strip().upper()
        try:
            _check_cancelled(cancel_event)
            thesis_text = (state.get("thesis_text") or "").strip()
            if state.get("halted_reason"):
                return {
                    "thesis_text": thesis_text,
                    "final_memo": None,
                }
            skill_prompt = get_skill_prompt("thesis-pressure-test")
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

            raw_transcript_meta = state.get("transcript_metadata")
            transcript_metadata = (
                TranscriptAuditRecord.model_validate(raw_transcript_meta)
                if raw_transcript_meta is not None
                else None
            )
            transcript_provenance = (
                f"Source: {transcript_metadata.source} | "
                f"Quarter: {transcript_metadata.quarter or 'N/A'} | "
                f"Call Date: {transcript_metadata.transcript_date or 'N/A'} | "
                f"Reference: {transcript_metadata.reference or 'N/A'}"
                if transcript_metadata is not None
                else "None (no earnings transcript evaluated)"
            )

            period_warnings = [
                str(entry).removeprefix("[WARNING]").strip()
                for entry in (state.get("audit_trail") or [])
                if str(entry).startswith("[WARNING]")
            ]
            periodic_records = [
                rec for rec in source_filings if rec.form.upper().startswith(("10-Q", "10-K"))
            ]
            new_audit_warnings: list[str] = []
            if (
                periodic_records
                and transcript_metadata is not None
                and transcript_metadata.transcript_date
                and periodic_records[0].filing_date
            ):
                try:
                    t_dt = datetime.strptime(transcript_metadata.transcript_date[:10], "%Y-%m-%d").date()
                    p_dt = datetime.strptime(periodic_records[0].filing_date[:10], "%Y-%m-%d").date()
                    if (t_dt - p_dt).days > 14:
                        mismatch_msg = (
                            f"Transcript call date ({t_dt.isoformat()}) is {(t_dt - p_dt).days} days "
                            f"after the latest filed {periodic_records[0].form} "
                            f"(filed {p_dt.isoformat()}, period {periodic_records[0].period_of_report or 'N/A'}); "
                            "the corresponding 10-Q/10-K for that call may not be filed yet."
                        )
                        logger.warning("%s", mismatch_msg)
                        period_warnings.append(mismatch_msg)
                        new_audit_warnings.append(f"[WARNING] {mismatch_msg}")
                except ValueError:
                    pass

            warnings_block = (
                "\n".join(f"- {w}" for w in period_warnings)
                if period_warnings
                else "None"
            )

            system_msg = SystemMessage(
                content=(
                    f"{skill_prompt}\n\n"
                    "You are executing the Thesis Synthesis step of an institutional equity "
                    f"research workflow.\n{mode_instruction}\n"
                    "When citing SEC filings or management earnings commentary, reference "
                    "the exact filing dates and transcript quarter/date from provenance."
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
                    f"### Upstream Pipeline Errors\n{errors_block}"
                )
            )
            client, fallback_client = _resolve_llm_with_fallback(llm, stage="synthesis")
            _check_cancelled(cancel_event)
            memo = _invoke_structured(
                client,
                InvestmentMemo,
                [system_msg, human_msg],
                fallback_llm=fallback_client,
                cancel_event=cancel_event,
            )
            _check_cancelled(cancel_event)
            memo_updates: dict[str, Any] = {
                "source_filings": source_filings,
                "transcript_metadata": transcript_metadata,
            }
            if not thesis_text:
                memo_updates["pillar_verdicts"] = []
                memo_updates["overall_thesis_status"] = "UNSPECIFIED"
            elif memo.pillar_verdicts:
                memo_updates["overall_thesis_status"] = derive_overall_thesis_status(
                    memo.pillar_verdicts
                )
            memo = memo.model_copy(update=memo_updates)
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
            err_msg = f"thesis_synthesis_node failed for '{ticker}': {exc}"
            logger.error("%s", err_msg)
            return {
                "final_memo": None,
                "errors": [err_msg],
            }

    return thesis_synthesis_node


def build_research_graph(
    llm: Any | None = None,
    *,
    cancel_event: threading.Event | None = None,
):
    """Build and compile the 4-node parallel fan-out / barrier fan-in LangGraph."""
    builder = StateGraph(ResearchState)

    def _compute_node(state: ResearchState) -> dict[str, Any]:
        _check_cancelled(cancel_event)
        result = compute_financials_node(state)
        _check_cancelled(cancel_event)
        return result

    builder.add_node(
        "financial_analysis_node",
        _make_financial_analysis_node(llm, cancel_event=cancel_event),
    )
    builder.add_node(
        "compute_financials_node",
        compute_financials_node if cancel_event is None else _compute_node,
    )
    builder.add_node(
        "transcript_analysis_node",
        _make_transcript_analysis_node(llm, cancel_event=cancel_event),
    )
    builder.add_node(
        "thesis_synthesis_node",
        _make_thesis_synthesis_node(llm, cancel_event=cancel_event),
    )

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
    transcript_provider: str | TranscriptProvider | None = None,
    transcript_source: str | None = None,
    transcript_reference: str | None = None,
    thesis_path: str | Path | None = None,
    footnote_topics: Sequence[str] | None = None,
    extra_footnote_keywords: Mapping[str, Sequence[str]] | None = None,
    on_progress: Callable[[int, str], None] | None = None,
    show_progress: bool = False,
    cancel_event: threading.Event | None = None,
    llm: Any | None = None,
) -> ResearchState:
    """Execute the multi-agent research graph for ``ticker`` and return final state."""
    _check_cancelled(cancel_event)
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

    normalized_topics = list(footnote_topics) if footnote_topics is not None else None
    normalized_extra_kw = (
        {str(k): list(v) for k, v in extra_footnote_keywords.items()}
        if extra_footnote_keywords is not None
        else None
    )

    preloaded_packet: dict[str, Any] | None = None
    if not has_local_fixture(normalized_ticker):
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
            return cast(
                ResearchState,
                {
                    "ticker": normalized_ticker,
                    "thesis_text": resolved_thesis,
                    "transcript_text": "",
                    "footnote_topics": normalized_topics,
                    "extra_footnote_keywords": normalized_extra_kw,
                    "financial_overrides": financial_overrides,
                    "financials": None,
                    "transcript_analysis": None,
                    "final_memo": None,
                    "source_filings": [],
                    "transcript_metadata": None,
                    "halted_reason": warning_msg,
                    "audit_trail": [f"[WARNING] {warning_msg}"],
                    "errors": [],
                },
            )
        except ResearchCancelledError:
            raise
        except Exception:  # noqa: BLE001
            # Let financial_analysis_node surface unexpected ingestion errors normally.
            preloaded_packet = None

    _check_cancelled(cancel_event)

    resolved_period: str | None = None
    alternate_periods: list[str] | None = None
    if isinstance(preloaded_packet, Mapping):
        fiscal_q = preloaded_packet.get("fiscal_quarter")
        report_period = preloaded_packet.get("period_of_report")
        resolved_period = (
            str(fiscal_q).strip()
            if fiscal_q
            else (str(report_period).strip() if report_period else None)
        )
        if (
            report_period
            and str(report_period).strip()
            and str(report_period).strip() != resolved_period
        ):
            alternate_periods = [str(report_period).strip()]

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

    graph = build_research_graph(llm=llm, cancel_event=cancel_event)
    initial_state: ResearchState = {
        "ticker": normalized_ticker,
        "thesis_text": resolved_thesis,
        "transcript_text": resolved_transcript,
        "footnote_topics": normalized_topics,
        "extra_footnote_keywords": normalized_extra_kw,
        "financial_overrides": financial_overrides,
        "financials": None,
        "transcript_analysis": None,
        "final_memo": None,
        "source_filings": [],
        "transcript_metadata": transcript_metadata,
        "audit_trail": [],
        "errors": [],
    }
    if preloaded_packet is not None:
        initial_state["preloaded_edgar_packet"] = preloaded_packet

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
            elif node_name in NODE_PROGRESS:
                target_pct, message = NODE_PROGRESS[node_name]
                next_pct = max(last_pct, target_pct)
            else:
                next_pct = last_pct
                message = f"Completed {node_name}"

            if node_errors:
                message = f"{node_name} finished with errors: {'; '.join(str(e) for e in node_errors)}"

            last_pct = next_pct
            _check_cancelled(cancel_event)
            progress_cb(next_pct, message)

    _check_cancelled(cancel_event)
    return cast(ResearchState, accumulated_state)
