"""Configured LLM client factory, structured invocation, retries, and fallback."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL_NAME = "google/gemini-4-hydrogen"
DEFAULT_FALLBACK_MODEL_NAME = "google/gemini-2.5-flash"
DEFAULT_LLM_MAX_TOKENS = 8_192
DEFAULT_LLM_MAX_TOKENS_CAP = 32_768

VALID_REASONING_EFFORTS: frozenset[str] = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
)
DEFAULT_STAGE_REASONING_EFFORT: dict[str, str] = {
    "financial": "low",
    "transcript": "low",
    "filing_diff": "low",
    "synthesis": "medium",
}
_STAGE_REASONING_ENV_VARS: dict[str, str] = {
    "financial": "LLM_FINANCIAL_REASONING_EFFORT",
    "transcript": "LLM_TRANSCRIPT_REASONING_EFFORT",
    "filing_diff": "LLM_FILING_DIFF_REASONING_EFFORT",
    "synthesis": "LLM_SYNTHESIS_REASONING_EFFORT",
}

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

logger = logging.getLogger(__name__)


class ResearchCancelledError(Exception):
    """Raised when an active research run is aborted by user request."""


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    """Raise ``ResearchCancelledError`` if ``cancel_event`` has been signalled."""
    if cancel_event is not None and cancel_event.is_set():
        raise ResearchCancelledError("Research run aborted by user.")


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
    """Resolve the optional fallback model slug used when the primary model fails.

    Checks ``FALLBACK_MODEL`` / ``LLM_FALLBACK_MODEL`` environment variables
    first (treating ``none``/``off``/``false``/``disabled`` as disabled), then
    defaults to ``DEFAULT_FALLBACK_MODEL_NAME`` on OpenRouter endpoints. Returns
    ``None`` when no fallback is configured or if it matches ``primary_model``.
    """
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


def _is_openrouter_endpoint(base_url: str | None) -> bool:
    """Return True when ``base_url`` targets OpenRouter."""
    return bool(base_url and "openrouter" in str(base_url).lower())


def _resolve_provider_endpoint() -> tuple[str | None, str | None, bool]:
    """Resolve ``(api_key, base_url, is_openrouter)`` from environment variables."""
    openrouter_key = os.getenv("OPENROUTER_API_KEY")
    api_key = openrouter_key or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENROUTER_BASE_URL") or (
        DEFAULT_OPENROUTER_BASE_URL if openrouter_key else None
    )
    return api_key, base_url, _is_openrouter_endpoint(base_url)


def _client_model_label(client: Any, default: str = "primary") -> str:
    """Return a readable model identifier for logging."""
    model_name = getattr(client, "model_name", None) or getattr(client, "model", None)
    return str(model_name) if model_name else default


def _get_llm(
    model: str | None = None,
    temperature: float = 0.0,
    *,
    stage: str | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
) -> ChatOpenAI:
    """Create a configured ``ChatOpenAI`` client from environment variables.

    Resolves model slug, API key/base URL (OpenRouter vs. OpenAI), output token
    limit, timeout/retry settings, and per-stage reasoning effort.
    """
    load_dotenv()
    resolved_model = model or os.getenv("DEFAULT_MODEL") or DEFAULT_MODEL_NAME
    api_key, base_url, is_openrouter = _resolve_provider_endpoint()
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
        # OpenRouter expects reasoning config inside extra_body; native OpenAI accepts reasoning_effort.
        if is_openrouter:
            kwargs["extra_body"] = {"reasoning": {"effort": resolved_effort}}
        else:
            kwargs["reasoning_effort"] = resolved_effort

    return ChatOpenAI(**kwargs)


def _resolve_llm_with_fallback(
    llm: Any | None,
    *,
    stage: str | None = None,
) -> tuple[Any, Any | None]:
    """Return ``(primary_client, fallback_client)`` for a pipeline stage.

    When an injected ``llm`` test double or custom client is supplied, respects
    its optional ``fallback_llm`` attribute directly without reading env config.
    """
    if llm is not None:
        return llm, getattr(llm, "fallback_llm", None)

    primary = _get_llm(stage=stage)
    # Inspect primary's resolved base URL rather than re-reading env blindly.
    client_base = getattr(primary, "openai_api_base", None)
    if client_base is not None:
        is_openrouter = _is_openrouter_endpoint(client_base)
    else:
        _, _, is_openrouter = _resolve_provider_endpoint()

    primary_model = _client_model_label(primary, default="")
    fallback_model = resolve_fallback_model(
        primary_model=primary_model or None,
        is_openrouter=is_openrouter,
    )
    if not fallback_model:
        return primary, None
    return primary, _get_llm(model=fallback_model, stage=stage)


def _is_token_limit_error(exc: Exception) -> bool:
    """Return True if an exception indicates input context or output length exhaustion."""
    exc_name = type(exc).__name__.lower()
    if "length" in exc_name and ("finish" in exc_name or "token" in exc_name):
        return True
    message = str(exc).lower()
    return any(marker in message for marker in _TOKEN_LIMIT_MARKERS)


def _is_schema_rejection_error(exc: Exception) -> bool:
    """Return True if a provider rejected strict JSON Schema / tool-calling parameters."""
    # Providers often return HTTP 400 when strict structured_output features are unsupported.
    if getattr(exc, "status_code", None) == 400:
        return True
    message = str(exc).lower()
    return any(marker in message for marker in _SCHEMA_REJECTION_MARKERS)


def _extract_json_payload(raw_response: Any) -> str:
    """Extract a raw JSON object string from an LLM response or fenced markdown block."""
    content = getattr(raw_response, "content", raw_response)
    if isinstance(content, list):
        # Handle multi-part content blocks returned by some chat-completion wrappers.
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

    # Fallback: slice between the outermost braces if commentary surrounds JSON.
    start_idx = text.find("{")
    end_idx = text.rfind("}")
    if start_idx != -1 and end_idx > start_idx:
        return text[start_idx : end_idx + 1]
    return text


def _validate_structured_result[TModel: BaseModel](result: Any, schema: type[TModel]) -> TModel:
    """Validate and coerce an already-parsed model instance or raw dict into ``schema``."""
    if isinstance(result, schema):
        return result
    return schema.model_validate(result)


def _call_llm_structured[TModel: BaseModel](
    client: Any,
    schema: type[TModel],
    messages: list[Any],
    cancel_event: threading.Event | None = None,
) -> TModel:
    """Execute a single structured LLM attempt with 3-tier schema compatibility fallback.

    Tries native strict JSON Schema output first, falls back to
    ``method='function_calling'`` on schema rejection, and finally injects the
    JSON Schema into a plain prompt if tool calling is also rejected.
    """
    _check_cancelled(cancel_event)

    # 1. Primary: native OpenAI/OpenRouter strict JSON Schema structured output
    try:
        result = client.with_structured_output(schema).invoke(messages)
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

    # 2. Fallback: Pydantic schema via function calling
    try:
        result = client.with_structured_output(
            schema, method="function_calling"
        ).invoke(messages)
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

    # 3. Last resort: prompt-based JSON Schema injection and manual validation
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
    raw_response = client.invoke(json_messages)
    _check_cancelled(cancel_event)
    payload = _extract_json_payload(raw_response)
    return schema.model_validate_json(payload)


def _with_bumped_max_tokens(
    client: Any,
    *,
    cap: int | None = None,
) -> tuple[Any, int | None]:
    """Return ``(updated_client, new_max_tokens)`` if ``client`` can raise ``max_tokens``.

    Increases the current token limit by at least 30% or +5,000 tokens up to
    ``cap`` (default ``LLM_MAX_TOKENS_CAP``). Returns ``(client, None)`` when
    already at cap or when the client object is not copyable/bindable.
    """
    max_cap = (
        cap
        if cap is not None
        else int(os.getenv("LLM_MAX_TOKENS_CAP", str(DEFAULT_LLM_MAX_TOKENS_CAP)))
    )
    current = getattr(client, "max_tokens", None)
    # Exclude booleans since bool subclasses int in Python.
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
    """Invoke structured output with token-limit retries and optional fallback model.

    Handles up to ``max_token_limit_retries`` output-token bumps per model. When
    ``retry_on_token_limit=False`` on the primary model, token-limit failures
    propagate immediately so callers (e.g. transcript analysis) can condense prompts
    first. Any non-cancellation primary failure triggers a one-time switch to
    ``fallback_llm`` when provided.
    """
    active_client = llm
    # Track fallback explicitly; token bumps replace active_client via model_copy().
    using_fallback = False
    token_retries = 0

    while True:
        _check_cancelled(cancel_event)
        try:
            return _call_llm_structured(
                active_client,
                schema,
                messages,
                cancel_event=cancel_event,
            )
        except ResearchCancelledError:
            raise
        except Exception as exc:
            if _is_token_limit_error(exc):
                _check_cancelled(cancel_event)
                if not retry_on_token_limit and not using_fallback:
                    # Allow caller (e.g., transcript_analysis_node) to condense prompt first.
                    raise
                if token_retries < max_token_limit_retries:
                    next_client, bumped = _with_bumped_max_tokens(active_client)
                    if bumped is not None:
                        token_retries += 1
                        logger.warning(
                            "%s structured output hit token limit; retrying with max_tokens=%d "
                            "(attempt %d/%d).",
                            schema.__name__,
                            bumped,
                            token_retries,
                            max_token_limit_retries,
                        )
                        active_client = next_client
                        continue
                    logger.error(
                        "%s structured output hit token limit and client cannot bump "
                        "max_tokens: %s",
                        schema.__name__,
                        exc,
                    )
                else:
                    logger.error(
                        "%s structured output exhausted token-limit retries (%d/%d): %s",
                        schema.__name__,
                        token_retries,
                        max_token_limit_retries,
                        exc,
                    )

            if fallback_llm is not None and not using_fallback:
                _check_cancelled(cancel_event)
                logger.warning(
                    "%s primary model '%s' failed (%s); falling back to '%s'.",
                    schema.__name__,
                    _client_model_label(llm),
                    exc,
                    _client_model_label(fallback_llm, "fallback"),
                )
                active_client = fallback_llm
                using_fallback = True
                token_retries = 0
                continue

            raise
