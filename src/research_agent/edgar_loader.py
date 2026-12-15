"""Live SEC EDGAR ingestion adapter powered by ``edgartools``."""

from __future__ import annotations

import logging
import os
import re
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from research_agent.schemas import FilingAuditRecord

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FootnoteSpec:
    """Declarative specification for matching and formatting a 10-Q footnote topic."""

    label: str
    keywords: tuple[str, ...]
    exclude_keywords: tuple[str, ...] = ()
    max_chars: int = 12000


DEFAULT_FOOTNOTE_TOPICS: tuple[str, ...] = (
    "sbc",
    "restructuring",
    "intangibles_software",
    "revenue_working_capital",
)

FOOTNOTE_TOPIC_REGISTRY: dict[str, FootnoteSpec] = {
    "sbc": FootnoteSpec(
        label="Stock-Based Compensation",
        keywords=(
            "stock-based compensation",
            "share-based compensation",
            "equity awards",
            "stock option",
        ),
    ),
    "restructuring": FootnoteSpec(
        label="Restructuring & Transformation",
        keywords=(
            "restructuring",
            "severance",
            "transformation",
            "exit or disposal",
        ),
    ),
    "intangibles_software": FootnoteSpec(
        label="Intangibles & Capitalized Software",
        keywords=(
            "intangible",
            "goodwill",
            "capitalized software",
            "internal-use software",
            "asc 350",
        ),
    ),
    "revenue_working_capital": FootnoteSpec(
        label="Revenue, RPO & Receivables",
        keywords=(
            "remaining performance obligations",
            "deferred revenue",
            "accounts receivable",
            "unbilled",
        ),
    ),
    "debt": FootnoteSpec(
        label="Debt & Credit Facilities",
        keywords=(
            "long-term debt",
            "credit facility",
            "senior notes",
            "term loan",
            "debt",
        ),
    ),
    "leases": FootnoteSpec(
        label="Leases",
        keywords=("operating lease", "finance lease", "right-of-use", "leases", "asc 842"),
    ),
    "segments": FootnoteSpec(
        label="Segment Information",
        keywords=("segment", "reportable segment", "operating segment"),
    ),
    "tax": FootnoteSpec(
        label="Income Taxes",
        keywords=("income tax", "effective tax rate", "deferred tax"),
    ),
    "acquisitions": FootnoteSpec(
        label="Business Combinations & Acquisitions",
        keywords=("business combination", "acquisition", "purchase price"),
    ),
}

_MDA_PRIORITY_KEYWORDS: tuple[str, ...] = (
    "liquidity",
    "capital resources",
    "non-gaap",
    "free cash flow",
    "adjusted ebitda",
    "adjusted operating",
    "cash flows",
    "gross margin",
    "results of operations",
)


def _ensure_writable_edgar_dirs() -> None:
    """Ensure ``edgartools`` data/cache directories point to writable locations."""
    if not os.getenv("EDGAR_LOCAL_DATA_DIR"):
        default_dir = Path.home() / ".edgar"
        try:
            default_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            fallback = Path(tempfile.gettempdir()) / "edgar_data"
            fallback.mkdir(parents=True, exist_ok=True)
            os.environ["EDGAR_LOCAL_DATA_DIR"] = str(fallback)

    if not os.getenv("EDGAR_CACHE_DIR"):
        default_cache = Path.home() / ".edgar_cache"
        try:
            default_cache.mkdir(parents=True, exist_ok=True)
        except OSError:
            fallback_cache = Path(tempfile.gettempdir()) / "edgar_cache"
            fallback_cache.mkdir(parents=True, exist_ok=True)
            os.environ["EDGAR_CACHE_DIR"] = str(fallback_cache)


def _import_edgar() -> Any:
    """Import ``edgar`` lazily after ensuring writable cache/data directories."""
    _ensure_writable_edgar_dirs()
    import edgar

    return edgar


def configure_edgar_identity() -> str:
    """Load ``SEC_EDGAR_IDENTITY`` from environment/``.env`` and call ``edgar.set_identity``."""
    load_dotenv()
    identity = (os.getenv("SEC_EDGAR_IDENTITY") or "").strip()
    if not identity:
        raise ValueError(
            "SEC_EDGAR_IDENTITY environment variable is not set. Set it in '.env' or your "
            "environment (e.g., SEC_EDGAR_IDENTITY='Your Name your.email@domain.com') "
            "before making live SEC EDGAR requests."
        )
    edgar = _import_edgar()
    edgar.set_identity(identity)
    return identity


def _render_statement(statement: Any) -> str:
    """Render an ``edgartools`` statement or object to Markdown/text safely."""
    if statement is None:
        return ""
    for attr in ("to_markdown", "markdown", "text"):
        method = getattr(statement, attr, None)
        if callable(method):
            try:
                rendered = method()
                if rendered:
                    return str(rendered).strip()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Statement rendering via '%s' failed: %s", attr, exc)
        elif isinstance(method, str) and method.strip():
            return method.strip()
    return str(statement).strip()


def _parse_date(value: Any) -> date | None:
    """Parse common SEC filing date values into ``datetime.date``."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    raw = str(value).strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%B %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(raw, fmt).date()
        except ValueError:
            continue
    return None


def _detect_period_basis(
    tenq: Any,
    income_md: str,
    cash_flow_md: str,
) -> tuple[str, str]:
    """Detect 3-month vs. 6M/9M YTD cash flow period basis from filing metadata and tables.

    Returns ``(human_label, cash_flow_period_basis_code)``.
    """
    combined = f"{income_md}\n{cash_flow_md}".lower()
    period_str = str(getattr(tenq, "period_of_report", "") or "")
    fiscal_period = ""

    fin = getattr(tenq, "financials", None)
    xb = getattr(fin, "xb", None) if fin is not None else None
    entity_info = getattr(xb, "entity_info", None) if xb is not None else None
    if isinstance(entity_info, Mapping):
        fiscal_period = str(entity_info.get("fiscal_period") or "").upper()

    if re.search(r"\b(9\s*months?|nine\s+months?|9m)\b", combined) or fiscal_period == "Q3":
        return (
            (
                "Q3 — 3-Month Income Statement + 9M YTD Cash Flow Statement "
                "(IMPORTANT: ensure OCF, CapEx, Capitalized Software, and Cash Flow SBC "
                "are all on the matching 9M_YTD basis when computing House FCF)"
            ),
            "9M_YTD",
        )
    if re.search(r"\b(6\s*months?|six\s+months?|6m)\b", combined) or fiscal_period == "Q2":
        return (
            (
                "Q2 — 3-Month Income Statement + 6M YTD Cash Flow Statement "
                "(IMPORTANT: ensure OCF, CapEx, Capitalized Software, and Cash Flow SBC "
                "are all on the matching 6M_YTD basis when computing House FCF)"
            ),
            "6M_YTD",
        )
    if re.search(r"\b(3\s*months?|three\s+months?|3m)\b", combined) or fiscal_period == "Q1":
        return (
            "Q1 — 3-Month Standalone Income Statement & 3-Month Cash Flow Statement",
            "3M",
        )

    parsed_period = _parse_date(period_str)
    if parsed_period is not None:
        return (
            (
                f"Period ending {parsed_period.isoformat()} — verify whether Cash Flow Statement "
                "columns are 3M standalone vs. 6M/9M YTD before computing House FCF"
            ),
            "UNKNOWN",
        )
    return (
        (
            "Unspecified period basis — verify whether Cash Flow Statement columns are 3M "
            "standalone vs. 6M/9M YTD before computing House FCF"
        ),
        "UNKNOWN",
    )


def _extract_candidate_notes(tenq: Any) -> list[tuple[str, str]]:
    """Collect ``(note_title, note_body)`` pairs from ``tenq.notes``, ``reports``, or text."""
    candidates: list[tuple[str, str]] = []
    seen_titles: set[str] = set()

    def _add_candidate(title: str, body: str) -> None:
        clean_title = " ".join(str(title).split()).strip()
        clean_body = str(body).strip()
        if not clean_title or not clean_body:
            return
        norm_key = clean_title.lower()
        if norm_key in seen_titles:
            return
        seen_titles.add(norm_key)
        candidates.append((clean_title, clean_body))

    notes = getattr(tenq, "notes", None)
    if notes is not None:
        try:
            note_iter: Iterable[Any] = list(notes)
        except TypeError:
            note_iter = []
        for note in note_iter:
            title = getattr(note, "title", None) or getattr(note, "short_name", None) or ""
            body = _render_statement(note)
            _add_candidate(str(title), body)

    if not candidates:
        reports = getattr(tenq, "reports", None)
        if reports is not None:
            try:
                report_iter: Iterable[Any] = list(reports)
            except TypeError:
                report_iter = []
            for report in report_iter:
                menu_cat = str(getattr(report, "menu_category", "") or "").lower()
                short_name = str(getattr(report, "short_name", "") or "")
                long_name = str(getattr(report, "long_name", "") or "")
                title = short_name or long_name
                if menu_cat and "note" not in menu_cat and "note" not in title.lower():
                    continue
                body = _render_statement(report)
                _add_candidate(title, body)

    if not candidates:
        raw_item1 = _extract_item_text(tenq, "Part I", "Item 1")
        if raw_item1:
            heading_pattern = re.compile(
                r"(?im)^(?:#+\s*)?(Note\s+\d+[^\n]{0,140})$"
            )
            matches = list(heading_pattern.finditer(raw_item1))
            for idx, match in enumerate(matches):
                title = match.group(1).strip()
                start = match.start()
                end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_item1)
                body = raw_item1[start:end].strip()
                _add_candidate(title, body)

    return candidates


def _matches_spec(text: str, spec: FootnoteSpec) -> bool:
    """Return True if ``text`` matches any keyword and no exclude_keywords."""
    lowered = text.lower()
    if spec.exclude_keywords and any(ex.lower() in lowered for ex in spec.exclude_keywords):
        return False
    return any(kw.lower() in lowered for kw in spec.keywords)


def _resolve_active_specs(
    topics: Sequence[str] | None,
    extra_keywords: Mapping[str, Sequence[str]] | None,
) -> dict[str, FootnoteSpec]:
    """Build active footnote specs from registry topics and runtime keyword overrides."""
    active_keys = list(DEFAULT_FOOTNOTE_TOPICS if topics is None else topics)
    if extra_keywords:
        for key in extra_keywords:
            if key not in active_keys:
                active_keys.append(key)

    specs: dict[str, FootnoteSpec] = {}
    for key in active_keys:
        base_spec = FOOTNOTE_TOPIC_REGISTRY.get(key)
        extra_kws = tuple(extra_keywords.get(key, ())) if extra_keywords else ()
        if base_spec is not None:
            merged_kws = tuple(dict.fromkeys([*base_spec.keywords, *extra_kws]))
            specs[key] = FootnoteSpec(
                label=base_spec.label,
                keywords=merged_kws,
                exclude_keywords=base_spec.exclude_keywords,
                max_chars=base_spec.max_chars,
            )
        elif extra_kws:
            specs[key] = FootnoteSpec(
                label=key.replace("_", " ").title(),
                keywords=extra_kws,
            )
        else:
            specs[key] = FootnoteSpec(
                label=key.replace("_", " ").title(),
                keywords=(key.replace("_", " "),),
            )
    return specs


def extract_targeted_footnotes(
    tenq: Any,
    topics: Sequence[str] | None = DEFAULT_FOOTNOTE_TOPICS,
    extra_keywords: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, str]:
    """Extract targeted 10-Q footnotes matching declarative registry specs.

    Matches note titles first and note body headers second, deduplicating
    multi-topic matches cleanly so each matched footnote appears once under a
    ``### Footnote [<topic_key>]: <Original Note Title>`` heading.
    """
    specs = _resolve_active_specs(topics, extra_keywords)
    candidates = _extract_candidate_notes(tenq)
    if not candidates or not specs:
        return {}

    assigned_indices: set[int] = set()
    grouped: dict[str, list[str]] = {}

    def _assign(topic_key: str, idx: int, title: str, body: str, max_chars: int) -> None:
        assigned_indices.add(idx)
        truncated = body[:max_chars].strip()
        if len(body) > max_chars:
            truncated += "\n[Truncated]"
        formatted = f"### Footnote [{topic_key}]: {title}\n{truncated}"
        grouped.setdefault(topic_key, []).append(formatted)

    # Pass 1: Match note titles first
    for idx, (title, body) in enumerate(candidates):
        if idx in assigned_indices:
            continue
        for topic_key, spec in specs.items():
            if _matches_spec(title, spec):
                _assign(topic_key, idx, title, body, spec.max_chars)
                break

    # Pass 2: Match note body headers second
    for idx, (title, body) in enumerate(candidates):
        if idx in assigned_indices:
            continue
        body_header = "\n".join(body.splitlines()[:8])[:500]
        for topic_key, spec in specs.items():
            if _matches_spec(body_header, spec):
                _assign(topic_key, idx, title, body, spec.max_chars)
                break

    return {topic_key: "\n\n".join(chunks) for topic_key, chunks in grouped.items()}


def _extract_item_text(tenq: Any, part: str, item: str) -> str:
    """Safely extract a 10-Q part/item string across ``edgartools`` lookup styles."""
    getter = getattr(tenq, "get_item_with_part", None)
    if callable(getter):
        try:
            text = getter(part, item)
            if text:
                return str(text).strip()
        except Exception as exc:  # noqa: BLE001
            logger.debug("get_item_with_part(%s, %s) failed: %s", part, item, exc)

    for key in (f"{part}, {item}", item):
        try:
            text = tenq[key]
            if text:
                return str(text).strip()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Item lookup tenq[%s] failed: %s", key, exc)
    return ""


def _extract_mda_excerpt(tenq: Any, max_chars: int = 12000) -> str:
    """Extract Part I, Item 2 MD&A prioritizing liquidity and Non-GAAP tables."""
    raw_mda = _extract_item_text(tenq, "Part I", "Item 2")
    if not raw_mda:
        return "[INFO] Part I, Item 2 (MD&A) not available in parsed 10-Q."
    if len(raw_mda) <= max_chars:
        return raw_mda

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw_mda) if p.strip()]
    priority_blocks: list[str] = []
    other_blocks: list[str] = []
    for para in paragraphs:
        lowered = para.lower()
        if any(kw in lowered for kw in _MDA_PRIORITY_KEYWORDS):
            priority_blocks.append(para)
        else:
            other_blocks.append(para)

    selected: list[str] = []
    used_chars = 0
    for block in [*priority_blocks, *other_blocks]:
        addition = len(block) + 2
        if used_chars + addition > max_chars:
            continue
        selected.append(block)
        used_chars += addition

    if not selected:
        return raw_mda[:max_chars].strip() + "\n[Truncated]"
    return "\n\n".join(selected) + "\n\n[Truncated]"


def _filing_has_item_202(filing: Any) -> bool:
    """Return True if an 8-K filing includes Item 2.02."""
    items = getattr(filing, "items", None) or []
    if isinstance(items, str):
        return "2.02" in items
    return any("2.02" in str(item) for item in items)


def _extract_exhibit_99_1_text(eightk_filing: Any) -> str:
    """Extract Exhibit 99.1 earnings release text/tables from an Item 2.02 8-K."""
    try:
        eightk_obj = eightk_filing.obj()
    except Exception:  # noqa: BLE001
        eightk_obj = None

    if eightk_obj is not None:
        press_releases = getattr(eightk_obj, "press_releases", None)
        if press_releases:
            try:
                first_release = press_releases[0]
                rendered = _render_statement(first_release)
                if rendered:
                    return rendered
            except Exception as exc:  # noqa: BLE001
                logger.debug("Failed rendering 8-K press_releases[0]: %s", exc)

    attachments = getattr(eightk_filing, "attachments", None)
    if attachments is not None:
        try:
            att_iter: Iterable[Any] = list(attachments)
        except TypeError:
            att_iter = []
        for att in att_iter:
            doc_type = str(getattr(att, "document_type", "") or "").upper()
            desc = str(getattr(att, "description", "") or "").upper()
            if doc_type in {"EX-99.1", "EX-99.01", "EX-99"} or "99.1" in doc_type or "RELEASE" in desc:
                rendered = _render_statement(att)
                if rendered:
                    return rendered

    if eightk_obj is not None:
        rendered = _render_statement(eightk_obj)
        if rendered:
            return rendered

    return _render_statement(eightk_filing)


def _format_iso_date(value: Any) -> str | None:
    """Format a date/datetime/string value to a string if non-empty."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    raw = str(value).strip()
    return raw or None


def _normalize_filing_items(raw_items: Any) -> list[str]:
    """Normalize ``filing.items`` into a clean list of item strings."""
    if raw_items is None:
        return []
    if isinstance(raw_items, str):
        return [part.strip() for part in raw_items.split(",") if part.strip()]
    try:
        return [str(item).strip() for item in raw_items if str(item).strip()]
    except TypeError:
        return [str(raw_items).strip()] if str(raw_items).strip() else []


def _build_filing_audit_record(
    filing: Any,
    *,
    description: str,
    form_override: str | None = None,
    period_override: str | None = None,
) -> FilingAuditRecord:
    """Build a ``FilingAuditRecord`` from an ``edgartools`` ``Filing`` object."""
    form = str(form_override or getattr(filing, "form", None) or "").strip()
    filing_date = _format_iso_date(getattr(filing, "filing_date", None)) or ""
    period_of_report = _format_iso_date(
        period_override if period_override is not None else getattr(filing, "period_of_report", None)
    )
    accession = str(
        getattr(filing, "accession_no", None)
        or getattr(filing, "accession_number", None)
        or ""
    ).strip()
    items = _normalize_filing_items(getattr(filing, "items", None))
    raw_url = getattr(filing, "homepage_url", None) or getattr(filing, "filing_url", None)
    sec_url = str(raw_url).strip() if raw_url else None

    return FilingAuditRecord(
        form=form,
        filing_date=filing_date,
        period_of_report=period_of_report,
        accession_number=accession,
        items=items,
        description=description,
        sec_url=sec_url,
    )


def _format_provenance_block(records: Sequence[FilingAuditRecord]) -> str:
    """Format a compact SEC Filing Provenance header block for LLM context."""
    if not records:
        return "## SEC Filing Provenance\n- None"
    lines = ["## SEC Filing Provenance"]
    for rec in records:
        items_suffix = f" | Items: {', '.join(rec.items)}" if rec.items else ""
        desc_suffix = f" — {rec.description}" if rec.description else ""
        lines.append(
            f"- **{rec.form}** | Filed: `{rec.filing_date or 'Unknown'}` | "
            f"Period: `{rec.period_of_report or 'N/A'}` | "
            f"Accession: `{rec.accession_number or 'N/A'}`{items_suffix}{desc_suffix}"
        )
    return "\n".join(lines)


def _fetch_concurrent_8k_202(
    company: Any,
    tenq_filing: Any,
    max_chars: int = 16000,
) -> tuple[str, FilingAuditRecord | None]:
    """Find the closest concurrent Item 2.02 8-K earnings release for a 10-Q."""
    try:
        eightk_filings = company.get_filings(form="8-K")
    except Exception as exc:  # noqa: BLE001
        return f"[INFO] Unable to query Form 8-K filings: {exc}", None

    if not eightk_filings:
        return "[INFO] No Form 8-K filings found.", None

    tenq_date = _parse_date(getattr(tenq_filing, "filing_date", None))
    try:
        recent_8ks = list(eightk_filings.head(15))
    except AttributeError:
        recent_8ks = list(eightk_filings)[:15]

    candidates: list[tuple[int, Any]] = []
    for filing in recent_8ks:
        if not _filing_has_item_202(filing):
            continue
        filing_dt = _parse_date(getattr(filing, "filing_date", None))
        if tenq_date is not None and filing_dt is not None:
            delta_days = abs((tenq_date - filing_dt).days)
            if delta_days > 45:
                continue
            candidates.append((delta_days, filing))
        else:
            candidates.append((0, filing))

    if not candidates:
        return (
            "[INFO] No concurrent Item 2.02 Form 8-K earnings release found within 45 days of the 10-Q.",
            None,
        )

    candidates.sort(key=lambda pair: pair[0])
    chosen_filing = candidates[0][1]
    filing_dt_str = _format_iso_date(getattr(chosen_filing, "filing_date", None)) or "unknown"
    exhibit_text = _extract_exhibit_99_1_text(chosen_filing)
    if not exhibit_text:
        return (
            (
                f"[INFO] Concurrent Item 2.02 Form 8-K (filed {filing_dt_str}) had no "
                "extractable Exhibit 99.1 text."
            ),
            None,
        )

    if len(exhibit_text) > max_chars:
        exhibit_text = exhibit_text[:max_chars].strip() + "\n[Truncated]"

    record = _build_filing_audit_record(
        chosen_filing,
        description="Concurrent earnings release (Exhibit 99.1)",
        form_override=str(getattr(chosen_filing, "form", None) or "8-K"),
    )
    return (
        f"Form 8-K Item 2.02 (Filed: {filing_dt_str}) — Exhibit 99.1:\n\n{exhibit_text}",
        record,
    )


def load_live_edgar_packet(
    ticker: str,
    *,
    footnote_topics: Sequence[str] | None = None,
    extra_footnote_keywords: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Fetch the latest 10-Q, targeted footnotes, MD&A, and concurrent 8-K 2.02 from SEC EDGAR."""
    normalized_ticker = ticker.strip().upper()
    if not normalized_ticker:
        raise ValueError("Ticker symbol must be a non-empty string.")

    configure_edgar_identity()
    edgar = _import_edgar()

    company = edgar.Company(normalized_ticker)
    filings_10q = company.get_filings(form="10-Q")
    tenq_filing = filings_10q.latest() if filings_10q is not None else None
    if tenq_filing is None:
        raise FileNotFoundError(
            f"No Form 10-Q filings found on SEC EDGAR for ticker '{normalized_ticker}'."
        )

    tenq = tenq_filing.obj()
    if tenq is None:
        raw_text = _render_statement(tenq_filing)
        period_of_report = _format_iso_date(getattr(tenq_filing, "period_of_report", None)) or ""
        filing_date = _format_iso_date(getattr(tenq_filing, "filing_date", None)) or ""
        fallback_record = _build_filing_audit_record(
            tenq_filing,
            description="Primary quarterly report (raw fallback)",
            form_override=str(getattr(tenq_filing, "form", None) or "10-Q"),
            period_override=period_of_report or None,
        )
        provenance_block = _format_provenance_block([fallback_record])
        return {
            "filing_text": (
                f"# {normalized_ticker} Latest 10-Q (Raw Fallback)\n\n"
                f"{provenance_block}\n\n{raw_text}"
            ),
            "source_filings": [fallback_record],
            "ticker": normalized_ticker,
            "period_of_report": period_of_report,
            "filing_date": filing_date,
            "period_basis": "Raw fallback — verify 3M vs. YTD cash flow columns",
            "cash_flow_period_basis": "UNKNOWN",
        }

    financials = getattr(tenq, "financials", None)
    income_stmt = financials.income_statement() if financials is not None else getattr(tenq, "income_statement", None)
    balance_stmt = financials.balance_sheet() if financials is not None else getattr(tenq, "balance_sheet", None)
    cash_flow_stmt = (
        financials.cash_flow_statement()
        if financials is not None
        else getattr(tenq, "cash_flow_statement", None)
    )

    income_md = _render_statement(income_stmt)
    balance_md = _render_statement(balance_stmt)
    cash_flow_md = _render_statement(cash_flow_stmt)

    if not any([income_md, balance_md, cash_flow_md]):
        item1_fallback = _extract_item_text(tenq, "Part I", "Item 1") or _render_statement(tenq_filing)
        statements_block = f"### Item 1 Raw Statements Fallback\n{item1_fallback[:16000]}"
    else:
        statements_block = (
            f"### Consolidated Statements of Operations\n{income_md or '[Unavailable]'}\n\n"
            f"### Consolidated Balance Sheets\n{balance_md or '[Unavailable]'}\n\n"
            f"### Consolidated Statements of Cash Flows\n{cash_flow_md or '[Unavailable]'}"
        )

    period_of_report = (
        _format_iso_date(getattr(tenq, "period_of_report", None))
        or _format_iso_date(getattr(tenq_filing, "period_of_report", None))
        or ""
    )
    filing_date = (
        _format_iso_date(getattr(tenq, "filing_date", None))
        or _format_iso_date(getattr(tenq_filing, "filing_date", None))
        or ""
    )
    company_name = str(getattr(tenq, "company", "") or getattr(company, "name", "") or normalized_ticker)

    period_basis_label, cf_basis_code = _detect_period_basis(tenq, income_md, cash_flow_md)

    footnotes_dict = extract_targeted_footnotes(
        tenq,
        topics=footnote_topics,
        extra_keywords=extra_footnote_keywords,
    )
    footnotes_block = (
        "\n\n".join(footnotes_dict.values())
        if footnotes_dict
        else "[INFO] No targeted footnotes matched the active footnote registry."
    )

    mda_block = _extract_mda_excerpt(tenq)
    concurrent_8k_block, eightk_record = _fetch_concurrent_8k_202(company, tenq_filing)

    tenq_record = _build_filing_audit_record(
        tenq_filing,
        description="Primary quarterly report",
        form_override=str(getattr(tenq_filing, "form", None) or "10-Q"),
        period_override=period_of_report or None,
    )
    source_filings: list[FilingAuditRecord] = [tenq_record]
    if eightk_record is not None:
        source_filings.append(eightk_record)

    provenance_block = _format_provenance_block(source_filings)

    sections = [
        f"# {company_name} ({normalized_ticker}) — Live SEC EDGAR Research Packet",
        (
            f"**Form:** {getattr(tenq_filing, 'form', '10-Q')} | "
            f"**Period of Report:** {period_of_report or 'Unknown'} | "
            f"**Filed:** {filing_date or 'Unknown'}\n"
            f"**Period Basis:** {period_basis_label}\n"
            f"**`cash_flow_period_basis`:** `{cf_basis_code}`"
        ),
        provenance_block,
        f"## Item 1. Primary Financial Statements\n\n{statements_block}",
        f"## Targeted Accounting Footnotes\n\n{footnotes_block}",
        f"## Part I, Item 2 — Management's Discussion & Analysis (MD&A)\n\n{mda_block}",
        f"## Concurrent Form 8-K (Item 2.02) — Exhibit 99.1 Earnings Release\n\n{concurrent_8k_block}",
    ]

    return {
        "filing_text": "\n\n---\n\n".join(sections),
        "source_filings": source_filings,
        "ticker": normalized_ticker,
        "period_of_report": period_of_report,
        "filing_date": filing_date,
        "period_basis": period_basis_label,
        "cash_flow_period_basis": cf_basis_code,
    }
