"""Deterministic financial and fixture-retrieval tools for research agents."""

from __future__ import annotations

import math
from decimal import Decimal
from pathlib import Path

from langchain_core.tools import tool

DEFAULT_FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures"

_TICKER_DIRECTORY_ALIASES: dict[str, str] = {
    "ACME": "acme_corp",
}


def _resolve_ticker_fixture_dir(
    ticker: str,
    fixtures_dir: Path = DEFAULT_FIXTURES_DIR,
) -> Path:
    """Resolve the fixture directory for an equity ticker symbol."""
    normalized = ticker.strip().upper()
    if not normalized:
        raise ValueError("Ticker symbol must be a non-empty string.")

    candidates: list[str] = []
    if normalized in _TICKER_DIRECTORY_ALIASES:
        candidates.append(_TICKER_DIRECTORY_ALIASES[normalized])
    candidates.extend([normalized.lower(), f"{normalized.lower()}_corp"])

    for candidate in candidates:
        candidate_path = fixtures_dir / candidate
        if candidate_path.is_dir():
            return candidate_path

    raise FileNotFoundError(
        f"No fixture directory found for ticker '{normalized}' under '{fixtures_dir}'."
    )


def _read_fixture_document(ticker: str, filename: str) -> str:
    """Read a UTF-8 markdown fixture document for the requested ticker."""
    fixture_dir = _resolve_ticker_fixture_dir(ticker)
    file_path = fixture_dir / filename
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Expected fixture document '{filename}' not found for ticker '{ticker}' at '{file_path}'."
        )
    return file_path.read_text(encoding="utf-8")


@tool
def fetch_filing_excerpt(ticker: str) -> str:
    """Fetch the SEC 10-Q filing excerpt and accounting footnotes for a ticker."""
    return _read_fixture_document(ticker, "10q_excerpt.md")


@tool
def fetch_earnings_transcript(ticker: str) -> str:
    """Fetch the quarterly earnings call transcript (prepared remarks and Q&A) for a ticker."""
    return _read_fixture_document(ticker, "earnings_transcript.md")


@tool
def fetch_investment_thesis(ticker: str) -> str:
    """Fetch the existing bull/base investment thesis document for a ticker."""
    return _read_fixture_document(ticker, "investment_thesis.md")


@tool
def verify_ebit_bridge(gaap_ebit: float, adjustments: list[float]) -> float:
    """Deterministically compute house-adjusted EBIT from GAAP EBIT and approved adjustments.

    Uses exact decimal summation so the LLM never relies on mental arithmetic.
    """
    if not math.isfinite(gaap_ebit):
        raise ValueError(f"gaap_ebit must be a finite number, got {gaap_ebit!r}.")

    total = Decimal(str(gaap_ebit))
    for idx, value in enumerate(adjustments):
        if not math.isfinite(value):
            raise ValueError(f"Adjustment at index {idx} must be finite, got {value!r}.")
        total += Decimal(str(value))

    return float(total)
