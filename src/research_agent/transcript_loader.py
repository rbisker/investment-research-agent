"""Modular earnings transcript loader with local file and pluggable remote providers."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

import httpx

from research_agent.schemas import TranscriptAuditRecord
from research_agent.tools import (
    DEFAULT_FIXTURES_DIR,
    _resolve_ticker_fixture_dir,
    extract_pdf_text,
    fetch_earnings_transcript,
    has_local_fixture,
)

logger = logging.getLogger(__name__)

DEFAULT_TRANSCRIPTS_DIR = Path(__file__).resolve().parents[2] / "transcripts"
SUPPORTED_TRANSCRIPT_EXTENSIONS: tuple[str, ...] = (".md", ".txt", ".pdf")

_YYYY_Q_RE = re.compile(r"^(\d{4})[-_\s]?Q([1-4])$", re.IGNORECASE)
_Q_YYYY_RE = re.compile(r"^Q([1-4])[-_\s]?(\d{4})$", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})(?:-\d{2})?$")

_HEADER_Q_YEAR_RE = re.compile(
    r"\bQ([1-4])(?:\s+Fiscal\s+Year|\s+FY)?[\s_-]+(20\d{2})\b",
    re.IGNORECASE,
)
_HEADER_YEAR_Q_RE = re.compile(r"\b(20\d{2})\s*[-_]?\s*Q([1-4])\b", re.IGNORECASE)
_HEADER_ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_HEADER_MONTH_DATE_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)\.?\s+(\d{1,2}),\s+(20\d{2})\b",
    re.IGNORECASE,
)


def extract_transcript_period_and_date(
    text: str,
    *,
    fallback_hint: str | None = None,
) -> tuple[str | None, str | None]:
    """Extract ``(quarter, iso_date)`` from transcript header text or filename hint."""
    header = "\n".join(text.splitlines()[:25])[:2000]
    search_space = f"{header}\n{fallback_hint}" if fallback_hint else header

    quarter: str | None = None
    if match := _HEADER_Q_YEAR_RE.search(search_space):
        quarter = f"Q{match.group(1)} {match.group(2)}"
    elif match := _HEADER_YEAR_Q_RE.search(search_space):
        quarter = f"{match.group(1)}Q{match.group(2)}"

    iso_date: str | None = None
    if match := _HEADER_ISO_DATE_RE.search(header):
        candidate = match.group(1)
        try:
            datetime.strptime(candidate, "%Y-%m-%d")
            iso_date = candidate
        except ValueError:
            pass

    if iso_date is None and (match := _HEADER_MONTH_DATE_RE.search(header)):
        month_raw = match.group(1).rstrip(".")
        if month_raw.lower() == "sept":
            month_raw = "Sep"
        date_str = f"{month_raw} {match.group(2)}, {match.group(3)}"
        for fmt in ("%B %d, %Y", "%b %d, %Y"):
            try:
                iso_date = datetime.strptime(date_str, fmt).date().isoformat()
                break
            except ValueError:
                continue

    return quarter, iso_date


@runtime_checkable
class TranscriptProvider(Protocol):
    """Protocol for earnings transcript retrieval providers."""

    def fetch_transcript(self, ticker: str, *, period: str | None = None) -> str | None:
        """Return transcript text for ``ticker`` (and optional ``period``), or ``None``."""
        ...


def read_transcript_file(file_path: str | Path) -> str:
    """Read transcript text from a ``.md``, ``.txt``, or ``.pdf`` file."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Transcript file not found at '{path}'.")

    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return path.read_text(encoding="utf-8").strip()
    if suffix == ".pdf":
        try:
            return extract_pdf_text(path).strip()
        except ImportError as exc:
            raise RuntimeError(
                f"Cannot read PDF transcript '{path}': 'pypdf' is not available."
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"Failed to extract text from PDF transcript '{path}': {exc}"
            ) from exc

    supported = ", ".join(SUPPORTED_TRANSCRIPT_EXTENSIONS)
    raise ValueError(
        f"Unsupported transcript format '{suffix}' for '{path.name}'. Supported: {supported}."
    )


def is_render_environment() -> bool:
    """Return True when running inside a Render deployment environment."""
    return any(
        bool((os.getenv(var) or "").strip())
        for var in ("RENDER", "RENDER_SERVICE_ID", "RENDER_INSTANCE_ID")
    )


def should_cache_transcripts_locally(*, cache_locally: bool | None = None) -> bool:
    """Enable local-only transcript caching when running locally outside Render.

    Never caches on Render (``RENDER`` / ``RENDER_SERVICE_ID`` / ``RENDER_INSTANCE_ID``).
    Defaults to ``False`` during ``pytest`` runs unless explicitly opted in via
    ``cache_locally=True`` or ``TRANSCRIPT_CACHE_LOCAL=true``.
    """
    if is_render_environment():
        return False
    if cache_locally is not None:
        return cache_locally
    explicit = os.getenv("TRANSCRIPT_CACHE_LOCAL")
    if explicit is not None and explicit.strip():
        normalized = explicit.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    return not os.getenv("PYTEST_CURRENT_TEST")


class LocalTranscriptProvider:
    """Active default transcript provider reading locally downloaded files."""

    def __init__(
        self,
        transcripts_dir: Path = DEFAULT_TRANSCRIPTS_DIR,
        *,
        cache_dir: Path | None = None,
    ) -> None:
        self.transcripts_dir = Path(transcripts_dir)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else self.transcripts_dir / ".cache"

    @staticmethod
    def _period_stems(
        normalized_ticker: str,
        periods: Sequence[str | None],
    ) -> list[str]:
        stems: list[str] = []
        variants: list[str] = []
        for raw_item in periods:
            if not raw_item or not raw_item.strip():
                continue
            raw_period = raw_item.strip()
            norm_q = _normalize_quarter(raw_period)
            for cand in (
                norm_q,
                raw_period.replace(" ", "_"),
                raw_period.replace(" ", ""),
                raw_period,
            ):
                if cand and cand not in variants:
                    variants.append(cand)
        for p_var in variants:
            stems.extend(
                [
                    f"{normalized_ticker}_{p_var}",
                    f"{normalized_ticker.lower()}_{p_var.lower()}",
                ]
            )
        return stems

    def find_transcript_path(
        self,
        ticker: str,
        *,
        period: str | None = None,
        alternate_periods: Sequence[str] | None = None,
        include_cache: bool = False,
    ) -> Path | None:
        """Locate the matching transcript file path under ``transcripts_dir`` (and local cache)."""
        normalized_ticker = ticker.strip().upper()
        if not normalized_ticker:
            return None

        period_stems = self._period_stems(
            normalized_ticker,
            [period, *(alternate_periods or ())],
        )

        if self.transcripts_dir.is_dir():
            for stem in period_stems:
                for ext in SUPPORTED_TRANSCRIPT_EXTENSIONS:
                    candidate = self.transcripts_dir / f"{stem}{ext}"
                    if candidate.is_file():
                        return candidate

        if include_cache and period_stems and self.cache_dir.is_dir():
            for stem in period_stems:
                for ext in SUPPORTED_TRANSCRIPT_EXTENSIONS:
                    candidate = self.cache_dir / f"{stem}{ext}"
                    if candidate.is_file():
                        return candidate

        if self.transcripts_dir.is_dir():
            for stem in (normalized_ticker, normalized_ticker.lower()):
                for ext in SUPPORTED_TRANSCRIPT_EXTENSIONS:
                    candidate = self.transcripts_dir / f"{stem}{ext}"
                    if candidate.is_file():
                        return candidate

        if include_cache and not period_stems and self.cache_dir.is_dir():
            cached_matches = [
                p
                for p in sorted(self.cache_dir.glob(f"{normalized_ticker}_*"), reverse=True)
                if p.is_file() and p.suffix.lower() in SUPPORTED_TRANSCRIPT_EXTENSIONS
            ]
            if cached_matches:
                return cached_matches[0]
        return None

    def fetch_transcript(self, ticker: str, *, period: str | None = None) -> str | None:
        """Look up ``{TICKER}_{PERIOD}.*`` or ``{TICKER}.*`` under ``transcripts_dir``."""
        candidate = self.find_transcript_path(ticker, period=period)
        if candidate is None:
            return None
        text = read_transcript_file(candidate)
        return text or None


class WebScraperTranscriptProvider:
    """Extension hook for future web-scraped transcript sources (e.g., Seeking Alpha)."""

    def fetch_transcript(self, ticker: str, *, period: str | None = None) -> str | None:
        """Raise ``NotImplementedError`` until a web scraper backend is configured."""
        raise NotImplementedError("WebScraperTranscriptProvider not configured yet")


def _normalize_quarter(period: str) -> str | None:
    """Normalize common period representations into Alpha Vantage ``YYYYQM`` format."""
    raw = period.strip()
    if not raw:
        return None
    if match := _YYYY_Q_RE.fullmatch(raw):
        return f"{match.group(1)}Q{match.group(2)}"
    if match := _Q_YYYY_RE.fullmatch(raw):
        return f"{match.group(2)}Q{match.group(1)}"
    if match := _ISO_DATE_RE.fullmatch(raw):
        month = int(match.group(2))
        if 1 <= month <= 12:
            quarter = ((month - 1) // 3) + 1
            return f"{match.group(1)}Q{quarter}"
    return None


def _recent_quarters(count: int = 4) -> list[str]:
    """Return the most recent ``count`` calendar quarters in ``YYYYQM`` descending order."""
    now = datetime.now(UTC)
    year = now.year
    quarter = ((now.month - 1) // 3) + 1
    quarters: list[str] = []
    for _ in range(count):
        quarters.append(f"{year}Q{quarter}")
        quarter -= 1
        if quarter == 0:
            quarter = 4
            year -= 1
    return quarters


class AlphaVantageTranscriptProvider:
    """Fetch earnings call transcripts via Alpha Vantage ``EARNINGS_CALL_TRANSCRIPT``."""

    ENDPOINT = "https://www.alphavantage.co/query"

    def __init__(self, api_key: str | None = None, *, timeout: float = 20.0) -> None:
        self._explicit_api_key = api_key
        self.timeout = timeout

    @property
    def api_key(self) -> str | None:
        return (self._explicit_api_key or os.getenv("ALPHAVANTAGE_API_KEY") or "").strip() or None

    def _format_transcript(
        self,
        symbol: str,
        quarter: str,
        turns: list[object],
        call_date: str | None = None,
    ) -> str | None:
        """Format speaker, title, and content turns into Markdown, ignoring sentiment."""
        blocks: list[str] = []
        for turn in turns:
            if not isinstance(turn, dict):
                continue
            speaker = str(turn.get("speaker") or "").strip()
            title = str(turn.get("title") or "").strip()
            content = str(turn.get("content") or "").strip()
            if not content:
                continue

            if speaker and title:
                blocks.append(f"**{speaker} ({title}):**\n{content}")
            elif speaker:
                blocks.append(f"**{speaker}:**\n{content}")
            else:
                blocks.append(content)

        if not blocks:
            return None

        date_suffix = f" ({call_date})" if call_date else ""
        header = f"# {symbol} - {quarter} Earnings Call Transcript{date_suffix}"
        return f"{header}\n\n" + "\n\n".join(blocks)

    def fetch_transcript(
        self,
        ticker: str,
        *,
        period: str | None = None,
        alternate_periods: Sequence[str] | None = None,
    ) -> str | None:
        """Fetch transcript for ``ticker`` from Alpha Vantage, targeting known quarters first."""
        key = self.api_key
        normalized_ticker = ticker.strip().upper()
        if not key or not normalized_ticker:
            return None

        targeted_quarters: list[str] = []
        for raw_period in (period, *(alternate_periods or ())):
            if raw_period and raw_period.strip():
                normalized_q = _normalize_quarter(raw_period)
                if normalized_q and normalized_q not in targeted_quarters:
                    targeted_quarters.append(normalized_q)

        quarters = targeted_quarters if targeted_quarters else _recent_quarters(4)

        for quarter in quarters:
            params = {
                "function": "EARNINGS_CALL_TRANSCRIPT",
                "symbol": normalized_ticker,
                "quarter": quarter,
                "apikey": key,
            }
            try:
                resp = httpx.get(self.ENDPOINT, params=params, timeout=self.timeout)
                if resp.status_code != 200:
                    logger.warning(
                        "Alpha Vantage transcript request for '%s' (%s) returned HTTP %s: %s",
                        normalized_ticker,
                        quarter,
                        resp.status_code,
                        (resp.text or "")[:300],
                    )
                    return None

                payload = resp.json()
                if not isinstance(payload, dict):
                    return None

                for err_key in ("Error Message", "Information", "Note"):
                    if err_key in payload:
                        logger.warning(
                            "Alpha Vantage returned '%s' for '%s' (%s): %s",
                            err_key,
                            normalized_ticker,
                            quarter,
                            str(payload[err_key])[:300],
                        )
                        return None

                turns = payload.get("transcript")
                if isinstance(turns, list) and turns:
                    resolved_symbol = str(payload.get("symbol") or normalized_ticker).strip().upper()
                    resolved_quarter = str(payload.get("quarter") or quarter).strip().upper()
                    raw_date = (
                        payload.get("date")
                        or payload.get("call_date")
                        or payload.get("timestamp")
                    )
                    call_date = str(raw_date).strip()[:10] if raw_date else None
                    formatted = self._format_transcript(
                        resolved_symbol,
                        resolved_quarter,
                        turns,
                        call_date=call_date,
                    )
                    if formatted:
                        return formatted
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Alpha Vantage transcript request failed for '%s' (%s): %s",
                    normalized_ticker,
                    quarter,
                    exc,
                )
                return None

        return None


def get_transcript_provider(
    provider_name: str | None = None,
    *,
    transcripts_dir: Path = DEFAULT_TRANSCRIPTS_DIR,
    api_key: str | None = None,
) -> TranscriptProvider:
    """Instantiate a ``TranscriptProvider`` from explicit name or ``TRANSCRIPT_PROVIDER``."""
    resolved = (provider_name or os.getenv("TRANSCRIPT_PROVIDER") or "local").strip().lower()
    if resolved == "local":
        return LocalTranscriptProvider(transcripts_dir=transcripts_dir)
    if resolved in {"alpha_vantage", "alphavantage", "av"}:
        return AlphaVantageTranscriptProvider(api_key=api_key)
    if resolved in {"scraper", "web", "web_scraper"}:
        return WebScraperTranscriptProvider()
    raise ValueError(
        f"Unknown TRANSCRIPT_PROVIDER '{resolved}'. "
        "Expected 'local', 'alpha_vantage', or 'scraper'."
    )


def _build_audit_record(
    text: str,
    *,
    source: str,
    reference: str | None = None,
    fallback_hint: str | None = None,
) -> TranscriptAuditRecord:
    """Create a ``TranscriptAuditRecord`` by extracting quarter and date from ``text``."""
    quarter, transcript_date = extract_transcript_period_and_date(
        text, fallback_hint=fallback_hint
    )
    return TranscriptAuditRecord(
        source=source,
        quarter=quarter,
        transcript_date=transcript_date,
        reference=reference,
    )


def _write_local_transcript_cache(
    cache_dir: Path,
    ticker: str,
    text: str,
    *,
    quarter: str | None = None,
) -> Path | None:
    """Persist fetched transcript locally under ``cache_dir`` for offline test reuse."""
    safe_ticker = re.sub(r"[^A-Za-z0-9._-]", "_", ticker.strip().upper())
    raw_q = (quarter or "latest").strip().upper()
    safe_quarter = re.sub(r"[^A-Za-z0-9_-]", "_", raw_q) or "latest"
    target_path = cache_dir / f"{safe_ticker}_{safe_quarter}.md"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        target_path.write_text(text, encoding="utf-8")
        logger.info(
            "Cached transcript locally for '%s' (%s) at %s",
            safe_ticker,
            safe_quarter,
            target_path,
        )
        return target_path
    except OSError as exc:
        logger.debug("Failed to cache transcript to '%s': %s", target_path, exc)
        return None


def load_transcript_with_metadata(
    ticker: str,
    *,
    transcript_text: str | None = None,
    transcript_path: str | Path | None = None,
    period: str | None = None,
    alternate_periods: Sequence[str] | None = None,
    transcripts_dir: Path = DEFAULT_TRANSCRIPTS_DIR,
    fixtures_dir: Path | None = None,
    provider: str | TranscriptProvider | None = None,
    transcript_source: str | None = None,
    transcript_reference: str | None = None,
    cache_locally: bool | None = None,
) -> tuple[str, TranscriptAuditRecord | None]:
    """Resolve earnings transcript text and its structured ``TranscriptAuditRecord``.

    1. Explicit ``transcript_text`` string (if non-empty)
    2. Explicit ``transcript_path`` file (if provided)
    3. Local fixture transcript (when ``ticker`` is in ``fixtures/``)
    4. ``LocalTranscriptProvider`` lookup in ``transcripts/``, then configured
       remote provider (e.g., ``alpha_vantage`` or ``scraper``) when enabled
    5. ``("", None)`` when no transcript is available
    """
    if transcript_text is not None and transcript_text.strip():
        cleaned = transcript_text.strip()
        source = transcript_source or "inline"
        record = _build_audit_record(
            cleaned,
            source=source,
            reference=transcript_reference,
            fallback_hint=transcript_reference or period,
        )
        return cleaned, record

    if transcript_path is not None:
        cleaned = read_transcript_file(transcript_path)
        if not cleaned:
            return "", None
        path_obj = Path(transcript_path)
        record = _build_audit_record(
            cleaned,
            source="local_file",
            reference=str(path_obj),
            fallback_hint=path_obj.name,
        )
        return cleaned, record

    resolved_fixtures_dir = fixtures_dir if fixtures_dir is not None else DEFAULT_FIXTURES_DIR
    if has_local_fixture(ticker, fixtures_dir=resolved_fixtures_dir):
        try:
            fixture_dir = _resolve_ticker_fixture_dir(ticker, fixtures_dir=resolved_fixtures_dir)
            cleaned = fetch_earnings_transcript.invoke({"ticker": ticker}).strip()
            if cleaned:
                record = _build_audit_record(
                    cleaned,
                    source="fixture",
                    reference=f"{fixture_dir.name}/earnings_transcript.md",
                    fallback_hint=period,
                )
                return cleaned, record
        except FileNotFoundError:
            pass

    cache_enabled = should_cache_transcripts_locally(cache_locally=cache_locally)
    local_provider = LocalTranscriptProvider(transcripts_dir=transcripts_dir)
    matched_path = local_provider.find_transcript_path(
        ticker,
        period=period,
        alternate_periods=alternate_periods,
        include_cache=cache_enabled,
    )
    if matched_path is not None:
        local_result = read_transcript_file(matched_path)
        if local_result:
            is_cached_hit = local_provider.cache_dir in matched_path.parents
            record = _build_audit_record(
                local_result,
                source="local_cache" if is_cached_hit else "local_file",
                reference=str(matched_path),
                fallback_hint=matched_path.name,
            )
            return local_result, record

    if isinstance(provider, str) or provider is None:
        configured_name = (provider or os.getenv("TRANSCRIPT_PROVIDER") or "local").strip().lower()
        if configured_name != "local":
            configured_provider = get_transcript_provider(
                configured_name, transcripts_dir=transcripts_dir
            )
            if isinstance(configured_provider, AlphaVantageTranscriptProvider):
                fetched = configured_provider.fetch_transcript(
                    ticker,
                    period=period,
                    alternate_periods=alternate_periods,
                )
            else:
                fetched = configured_provider.fetch_transcript(ticker, period=period)
            if fetched:
                cleaned = fetched.strip()
                record = _build_audit_record(
                    cleaned,
                    source=configured_name,
                    reference=f"{configured_name}:{ticker.strip().upper()}",
                    fallback_hint=period,
                )
                if cache_enabled and configured_name in {"alpha_vantage", "alphavantage", "av"}:
                    cache_quarter = record.quarter or next(
                        (
                            q
                            for p in (period, *(alternate_periods or ()))
                            if p and (q := _normalize_quarter(p))
                        ),
                        None,
                    )
                    _write_local_transcript_cache(
                        local_provider.cache_dir,
                        ticker,
                        cleaned,
                        quarter=cache_quarter,
                    )
                return cleaned, record
    else:
        fetched = provider.fetch_transcript(ticker, period=period)
        if fetched:
            cleaned = fetched.strip()
            provider_label = type(provider).__name__
            record = _build_audit_record(
                cleaned,
                source=provider_label,
                reference=f"{provider_label}:{ticker.strip().upper()}",
                fallback_hint=period,
            )
            return cleaned, record

    return "", None


def load_transcript(
    ticker: str,
    *,
    transcript_text: str | None = None,
    transcript_path: str | Path | None = None,
    period: str | None = None,
    transcripts_dir: Path = DEFAULT_TRANSCRIPTS_DIR,
    fixtures_dir: Path | None = None,
    provider: str | TranscriptProvider | None = None,
) -> str:
    """Resolve earnings transcript text following priority order."""
    text, _record = load_transcript_with_metadata(
        ticker,
        transcript_text=transcript_text,
        transcript_path=transcript_path,
        period=period,
        transcripts_dir=transcripts_dir,
        fixtures_dir=fixtures_dir,
        provider=provider,
    )
    return text
