"""Modular earnings transcript loader with local file and pluggable scraper providers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol, runtime_checkable

from research_agent.tools import (
    DEFAULT_FIXTURES_DIR,
    extract_pdf_text,
    fetch_earnings_transcript,
    has_local_fixture,
)

DEFAULT_TRANSCRIPTS_DIR = Path(__file__).resolve().parents[2] / "transcripts"
SUPPORTED_TRANSCRIPT_EXTENSIONS: tuple[str, ...] = (".md", ".txt", ".pdf")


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


class LocalTranscriptProvider:
    """Active default transcript provider reading locally downloaded files."""

    def __init__(self, transcripts_dir: Path = DEFAULT_TRANSCRIPTS_DIR) -> None:
        self.transcripts_dir = Path(transcripts_dir)

    def fetch_transcript(self, ticker: str, *, period: str | None = None) -> str | None:
        """Look up ``{TICKER}_{PERIOD}.*`` or ``{TICKER}.*`` under ``transcripts_dir``."""
        normalized_ticker = ticker.strip().upper()
        if not normalized_ticker or not self.transcripts_dir.is_dir():
            return None

        stems: list[str] = []
        if period and period.strip():
            raw_period = period.strip()
            period_variants = list(
                dict.fromkeys(
                    [
                        raw_period.replace(" ", "_"),
                        raw_period.replace(" ", ""),
                        raw_period,
                    ]
                )
            )
            for p_var in period_variants:
                stems.extend(
                    [
                        f"{normalized_ticker}_{p_var}",
                        f"{normalized_ticker.lower()}_{p_var.lower()}",
                    ]
                )

        stems.extend([normalized_ticker, normalized_ticker.lower()])

        for stem in stems:
            for ext in SUPPORTED_TRANSCRIPT_EXTENSIONS:
                candidate = self.transcripts_dir / f"{stem}{ext}"
                if candidate.is_file():
                    text = read_transcript_file(candidate)
                    if text:
                        return text
        return None


class WebScraperTranscriptProvider:
    """Extension hook for future web-scraped transcript sources (e.g., Seeking Alpha)."""

    def fetch_transcript(self, ticker: str, *, period: str | None = None) -> str | None:
        """Raise ``NotImplementedError`` until a web scraper backend is configured."""
        raise NotImplementedError("WebScraperTranscriptProvider not configured yet")


def get_transcript_provider(
    provider_name: str | None = None,
    *,
    transcripts_dir: Path = DEFAULT_TRANSCRIPTS_DIR,
) -> TranscriptProvider:
    """Instantiate a ``TranscriptProvider`` from explicit name or ``TRANSCRIPT_PROVIDER``."""
    resolved = (provider_name or os.getenv("TRANSCRIPT_PROVIDER") or "local").strip().lower()
    if resolved == "local":
        return LocalTranscriptProvider(transcripts_dir=transcripts_dir)
    if resolved in {"scraper", "web", "web_scraper"}:
        return WebScraperTranscriptProvider()
    raise ValueError(
        f"Unknown TRANSCRIPT_PROVIDER '{resolved}'. Expected 'local' or 'scraper'."
    )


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
    """Resolve earnings transcript text following priority order.

    1. Explicit ``transcript_text`` string (if non-empty)
    2. Explicit ``transcript_path`` file (if provided)
    3. Local fixture transcript (when ``ticker`` is in ``fixtures/``)
    4. ``LocalTranscriptProvider`` lookup in ``transcripts/``, then configured
       scraper provider if ``TRANSCRIPT_PROVIDER=scraper`` (or custom provider)
    5. ``""`` when no transcript is available
    """
    if transcript_text is not None and transcript_text.strip():
        return transcript_text.strip()

    if transcript_path is not None:
        return read_transcript_file(transcript_path)

    resolved_fixtures_dir = fixtures_dir if fixtures_dir is not None else DEFAULT_FIXTURES_DIR
    if has_local_fixture(ticker, fixtures_dir=resolved_fixtures_dir):
        try:
            return fetch_earnings_transcript.invoke({"ticker": ticker})
        except FileNotFoundError:
            pass

    local_provider = LocalTranscriptProvider(transcripts_dir=transcripts_dir)
    local_result = local_provider.fetch_transcript(ticker, period=period)
    if local_result:
        return local_result

    if isinstance(provider, str) or provider is None:
        configured_name = (provider or os.getenv("TRANSCRIPT_PROVIDER") or "local").strip().lower()
        if configured_name != "local":
            configured_provider = get_transcript_provider(
                configured_name, transcripts_dir=transcripts_dir
            )
            scraped = configured_provider.fetch_transcript(ticker, period=period)
            if scraped:
                return scraped
    else:
        fetched = provider.fetch_transcript(ticker, period=period)
        if fetched:
            return fetched

    return ""
