"""Deterministic financial and fixture-retrieval tools for research agents."""

from __future__ import annotations

import math
from decimal import Decimal
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

DEFAULT_FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures"

SUPPORTED_DOC_EXTENSIONS: tuple[str, ...] = (".md", ".pdf", ".pptx")

_SEC_FILING_STEMS: tuple[str, ...] = ("10q_excerpt", "10k_excerpt")
_SEC_FILING_GLOBS: tuple[str, ...] = ("*10q*", "*10-q*", "*10k*", "*10-k*")

_PRESS_RELEASE_STEMS: tuple[str, ...] = (
    "press_release",
    "8k_item_2_02",
    "form_8k_item_2_02",
    "8k_2_02",
    "earnings_release",
)
_PRESS_RELEASE_GLOBS: tuple[str, ...] = ("*press*release*", "*8k*2*02*", "*8-k*2*02*")

_IR_PRESENTATION_STEMS: tuple[str, ...] = (
    "ir_presentation",
    "exhibit_99_2",
    "investor_presentation",
    "ir_deck",
)
_IR_PRESENTATION_GLOBS: tuple[str, ...] = (
    "*ir*presentation*",
    "*exhibit*99*2*",
    "*investor*presentation*",
)

_TICKER_DIRECTORY_ALIASES: dict[str, str] = {
    "ACME": "acme_corp",
    "WIDG": "widget_co",
}


def _resolve_ticker_fixture_dir(
    ticker: str,
    fixtures_dir: Path | None = None,
) -> Path:
    """Resolve the fixture directory for an equity ticker symbol."""
    normalized = ticker.strip().upper()
    if not normalized:
        raise ValueError("Ticker symbol must be a non-empty string.")

    base_dir = fixtures_dir if fixtures_dir is not None else DEFAULT_FIXTURES_DIR

    candidates: list[str] = []
    if normalized in _TICKER_DIRECTORY_ALIASES:
        candidates.append(_TICKER_DIRECTORY_ALIASES[normalized])
    candidates.extend([normalized.lower(), f"{normalized.lower()}_corp"])

    for candidate in candidates:
        candidate_path = base_dir / candidate
        if candidate_path.is_dir():
            return candidate_path

    raise FileNotFoundError(
        f"No fixture directory found for ticker '{normalized}' under '{base_dir}'."
    )


def has_local_fixture(
    ticker: str,
    fixtures_dir: Path | None = None,
) -> bool:
    """Return True if ``ticker`` maps to an existing directory under ``fixtures/``."""
    try:
        _resolve_ticker_fixture_dir(ticker, fixtures_dir=fixtures_dir)
    except (FileNotFoundError, ValueError):
        return False
    return True


def extract_pdf_text(file_path: Path) -> str:
    """Extract text page-by-page from a PDF file with ``[Page N]`` prefixes."""
    from pypdf import PdfReader

    reader = PdfReader(str(file_path))
    chunks: list[str] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            chunks.append(f"[Page {page_num}]\n{text}")
        else:
            chunks.append(f"[Page {page_num}]\n[No extractable text]")
    return "\n\n".join(chunks)


def _extract_pptx_shape_lines(shape: Any) -> list[str]:
    """Extract text frames, tables, and grouped sub-shapes from a PowerPoint shape."""
    lines: list[str] = []

    if getattr(shape, "has_text_frame", False):
        paragraphs = [p.text.strip() for p in shape.text_frame.paragraphs if p.text.strip()]
        if paragraphs:
            lines.append("\n".join(paragraphs))

    if getattr(shape, "has_table", False):
        table_rows: list[str] = []
        for row in shape.table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            table_rows.append(" | ".join(cells))
        if table_rows:
            lines.append("[Table]\n" + "\n".join(table_rows))

    if hasattr(shape, "shapes"):
        for subshape in shape.shapes:
            lines.extend(_extract_pptx_shape_lines(subshape))

    return lines


def extract_pptx_text(file_path: Path) -> str:
    """Extract text, tables, and speaker notes from a PPTX deck with ``[Slide N]`` prefixes."""
    from pptx import Presentation

    presentation = Presentation(str(file_path))
    chunks: list[str] = []

    for slide_num, slide in enumerate(presentation.slides, start=1):
        slide_parts: list[str] = []
        for shape in slide.shapes:
            slide_parts.extend(_extract_pptx_shape_lines(shape))

        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes_text = slide.notes_slide.notes_text_frame.text.strip()
            if notes_text:
                slide_parts.append(f"[Speaker Notes]\n{notes_text}")

        body = "\n".join(slide_parts).strip()
        if body:
            chunks.append(f"[Slide {slide_num}]\n{body}")
        else:
            chunks.append(f"[Slide {slide_num}]\n[Empty slide]")

    return "\n\n".join(chunks)


def extract_document_text(file_path: Path) -> str:
    """Read and extract text from a supported ``.md``, ``.pdf``, or ``.pptx`` file."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Document not found at '{file_path}'.")

    suffix = file_path.suffix.lower()
    if suffix == ".md":
        return file_path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        return extract_pdf_text(file_path)
    if suffix == ".pptx":
        return extract_pptx_text(file_path)

    supported = ", ".join(SUPPORTED_DOC_EXTENSIONS)
    raise ValueError(
        f"Unsupported document format '{suffix}' for '{file_path.name}'. Supported: {supported}."
    )


def _find_matching_documents(
    fixture_dir: Path,
    stems: tuple[str, ...],
    glob_patterns: tuple[str, ...] = (),
) -> list[Path]:
    """Locate matching documents in ``fixture_dir`` across supported extensions."""
    found: list[Path] = []
    seen: set[Path] = set()

    for stem in stems:
        for ext in SUPPORTED_DOC_EXTENSIONS:
            candidate = fixture_dir / f"{stem}{ext}"
            if candidate.is_file():
                resolved = candidate.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(candidate)

    for pattern in glob_patterns:
        for candidate in sorted(fixture_dir.glob(pattern)):
            if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_DOC_EXTENSIONS:
                resolved = candidate.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(candidate)

    return found


def _read_fixture_document(
    ticker: str,
    filename: str,
    fixtures_dir: Path | None = None,
) -> str:
    """Read a fixture document for the requested ticker, supporting multi-format fallbacks."""
    fixture_dir = _resolve_ticker_fixture_dir(ticker, fixtures_dir=fixtures_dir)
    file_path = fixture_dir / filename
    if file_path.is_file():
        return extract_document_text(file_path)

    stem = Path(filename).stem
    matches = _find_matching_documents(fixture_dir, (stem,))
    if matches:
        return extract_document_text(matches[0])

    raise FileNotFoundError(
        f"Expected fixture document '{filename}' not found for ticker '{ticker}' at '{file_path}'."
    )


def load_financial_documents(
    ticker: str,
    fixtures_dir: Path | None = None,
) -> dict[str, Any]:
    """Load required SEC filings and optional press release / IR deck for ``ticker``.

    Missing optional documents degrade gracefully into clear informational notes
    instead of raising ``FileNotFoundError``.
    """
    normalized_ticker = ticker.strip().upper()
    fixture_dir = _resolve_ticker_fixture_dir(normalized_ticker, fixtures_dir=fixtures_dir)

    sec_paths = _find_matching_documents(fixture_dir, _SEC_FILING_STEMS, _SEC_FILING_GLOBS)
    if not sec_paths:
        raise FileNotFoundError(
            f"No SEC filing excerpt (10q_excerpt or 10k_excerpt) found for ticker "
            f"'{normalized_ticker}' in '{fixture_dir}'."
        )

    sec_filings = [
        {"filename": path.name, "path": path, "content": extract_document_text(path)}
        for path in sec_paths
    ]

    press_paths = _find_matching_documents(fixture_dir, _PRESS_RELEASE_STEMS, _PRESS_RELEASE_GLOBS)
    press_release: dict[str, Any] | None = None
    if press_paths:
        pr_path = press_paths[0]
        press_release = {
            "filename": pr_path.name,
            "path": pr_path,
            "content": extract_document_text(pr_path),
        }

    ir_paths = _find_matching_documents(fixture_dir, _IR_PRESENTATION_STEMS, _IR_PRESENTATION_GLOBS)
    ir_presentation: dict[str, Any] | None = None
    if ir_paths:
        ir_path = ir_paths[0]
        ir_presentation = {
            "filename": ir_path.name,
            "path": ir_path,
            "content": extract_document_text(ir_path),
        }

    sections: list[str] = []
    for filing in sec_filings:
        sections.append(f"=== SOURCE: SEC FILING ({filing['filename']}) ===\n{filing['content']}")

    missing_optional_notes: list[str] = []
    if press_release is not None:
        sections.append(
            f"=== SOURCE: EARNINGS PRESS RELEASE ({press_release['filename']}) ===\n"
            f"{press_release['content']}"
        )
    else:
        pr_note = (
            f"[INFO] No optional earnings press release (Form 8-K Item 2.02) found for ticker "
            f"'{normalized_ticker}'. Proceeding with available financial documents."
        )
        missing_optional_notes.append(pr_note)
        sections.append(f"=== SOURCE: EARNINGS PRESS RELEASE ===\n{pr_note}")

    if ir_presentation is not None:
        sections.append(
            f"=== SOURCE: INVESTOR RELATIONS PRESENTATION ({ir_presentation['filename']}) ===\n"
            f"{ir_presentation['content']}"
        )
    else:
        ir_note = (
            f"[INFO] No optional investor relations presentation (Exhibit 99.2) found for ticker "
            f"'{normalized_ticker}'. Proceeding with available financial documents."
        )
        missing_optional_notes.append(ir_note)
        sections.append(f"=== SOURCE: INVESTOR RELATIONS PRESENTATION ===\n{ir_note}")

    return {
        "ticker": normalized_ticker,
        "sec_filings": sec_filings,
        "press_release": press_release,
        "ir_presentation": ir_presentation,
        "missing_optional_notes": missing_optional_notes,
        "combined_text": "\n\n".join(sections),
    }


@tool
def fetch_filing_excerpt(ticker: str) -> str:
    """Fetch the SEC 10-Q or 10-K filing excerpt and accounting footnotes for a ticker."""
    fixture_dir = _resolve_ticker_fixture_dir(ticker)
    sec_paths = _find_matching_documents(fixture_dir, _SEC_FILING_STEMS, _SEC_FILING_GLOBS)
    if not sec_paths:
        raise FileNotFoundError(
            f"Expected SEC filing excerpt (10q_excerpt or 10k_excerpt) not found for ticker "
            f"'{ticker}' in '{fixture_dir}'."
        )
    if len(sec_paths) == 1:
        return extract_document_text(sec_paths[0])

    return "\n\n".join(
        f"=== SEC FILING ({path.name}) ===\n{extract_document_text(path)}" for path in sec_paths
    )


@tool
def fetch_press_release(ticker: str) -> str:
    """Fetch the optional earnings press release (Form 8-K Item 2.02) if present for a ticker."""
    fixture_dir = _resolve_ticker_fixture_dir(ticker)
    press_paths = _find_matching_documents(fixture_dir, _PRESS_RELEASE_STEMS, _PRESS_RELEASE_GLOBS)
    if not press_paths:
        normalized = ticker.strip().upper()
        return (
            f"[INFO] No optional earnings press release (Form 8-K Item 2.02) found for ticker "
            f"'{normalized}' in '{fixture_dir}'. Proceeding without press release."
        )
    return extract_document_text(press_paths[0])


@tool
def fetch_ir_presentation(ticker: str) -> str:
    """Fetch the optional investor relations presentation (Exhibit 99.2) if present for a ticker."""
    fixture_dir = _resolve_ticker_fixture_dir(ticker)
    ir_paths = _find_matching_documents(fixture_dir, _IR_PRESENTATION_STEMS, _IR_PRESENTATION_GLOBS)
    if not ir_paths:
        normalized = ticker.strip().upper()
        return (
            f"[INFO] No optional investor relations presentation (Exhibit 99.2) found for ticker "
            f"'{normalized}' in '{fixture_dir}'. Proceeding without IR presentation."
        )
    return extract_document_text(ir_paths[0])


@tool
def fetch_financial_documents(ticker: str) -> str:
    """Fetch all available financial documents (10-Q/10-K, optional 8-K release, optional IR deck)."""
    return load_financial_documents(ticker)["combined_text"]


@tool
def fetch_earnings_transcript(ticker: str) -> str:
    """Fetch the quarterly earnings call transcript (prepared remarks and Q&A) for a ticker."""
    return _read_fixture_document(ticker, "earnings_transcript.md")


@tool
def fetch_investment_thesis(ticker: str) -> str:
    """Fetch the existing bull/base investment thesis document for a ticker."""
    return _read_fixture_document(ticker, "investment_thesis.md")


def read_optional_filing_diff(
    ticker: str,
    fixtures_dir: Path | None = None,
) -> str:
    """Read optional ``filing_diff.md`` for a local fixture ticker, returning ``''`` if absent."""
    try:
        return _read_fixture_document(ticker, "filing_diff.md", fixtures_dir=fixtures_dir).strip()
    except FileNotFoundError:
        return ""


@tool
def fetch_filing_diff(ticker: str) -> str:
    """Fetch optional SEC filing redline diffs (``filing_diff.md``) if present for a fixture ticker."""
    diff_text = read_optional_filing_diff(ticker)
    if not diff_text:
        normalized = ticker.strip().upper()
        return f"[INFO] No optional SEC filing diff fixture found for '{normalized}'."
    return diff_text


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
