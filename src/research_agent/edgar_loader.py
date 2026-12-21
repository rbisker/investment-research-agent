"""Live SEC EDGAR ingestion adapter powered by ``edgartools``."""

from __future__ import annotations

import difflib
import gc
import json
import logging
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from research_agent.schemas import FilingAuditRecord, ResearchCancelledError

logger = logging.getLogger(__name__)


class PendingPeriodicFilingError(RuntimeError):
    """Raised when a recent Item 2.02 8-K lacks a corresponding filed 10-Q/10-K."""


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
            "revenue recognition",
            "asc 606",
        ),
    ),
    "accounting_policies": FootnoteSpec(
        label="Significant Accounting Policies",
        keywords=(
            "significant accounting policies",
            "summary of significant accounting policies",
            "basis of presentation",
            "critical accounting",
            "use of estimates",
        ),
    ),
    "contingencies": FootnoteSpec(
        label="Commitments, Contingencies & Legal",
        keywords=(
            "commitments and contingencies",
            "contingencies",
            "legal proceedings",
            "litigation",
            "loss contingency",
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

DEFAULT_DIFF_FOOTNOTE_TOPICS: tuple[str, ...] = (
    "accounting_policies",
    "revenue_working_capital",
    "contingencies",
    "sbc",
    "restructuring",
    "intangibles_software",
)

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


def _clear_edgar_runtime_caches(edgar_mod: Any, *objects: Any) -> None:
    """Release heavy parsed attributes on ``edgar`` objects, clear LRU caches, and run GC."""
    for obj in objects:
        if obj is None:
            continue
        module_name = getattr(type(obj), "__module__", "")
        if not module_name.startswith("edgar"):
            continue
        obj_dict = getattr(obj, "__dict__", None)
        if isinstance(obj_dict, dict):
            for attr in (
                "_obj",
                "_xbrl",
                "_document",
                "_html",
                "_markdown",
                "_text",
                "_attachments",
                "_sgml",
            ):
                obj_dict.pop(attr, None)

    clear_fn = getattr(edgar_mod, "clear_cache", None)
    if callable(clear_fn):
        try:
            clear_fn(dry_run=False)
        except Exception as exc:  # noqa: BLE001
            logger.debug("edgar.clear_cache failed during cleanup: %s", exc)

    for mod_name, mod in list(sys.modules.items()):
        if not mod_name.startswith("edgar") or mod is None:
            continue
        for fn_name in ("get_filing_by_accession", "_get_cached_filings", "cached_search"):
            fn = getattr(mod, fn_name, None)
            cache_clear = getattr(fn, "cache_clear", None)
            if callable(cache_clear):
                try:
                    cache_clear()
                except Exception as exc:  # noqa: BLE001
                    logger.debug("cache_clear failed on %s.%s: %s", mod_name, fn_name, exc)

    gc.collect()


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


def _derive_fiscal_quarter(
    periodic_obj: Any,
    period_of_report: str,
    *,
    is_tenk: bool = False,
) -> str | None:
    """Derive fiscal ``YYYYQM`` token from filing XBRL metadata and ``period_of_report``."""
    fin = getattr(periodic_obj, "financials", None)
    xb = getattr(fin, "xb", None) if fin is not None else None
    entity_info = getattr(xb, "entity_info", None) if xb is not None else None

    fiscal_period = ""
    fiscal_year = ""
    if isinstance(entity_info, Mapping):
        fiscal_period = str(entity_info.get("fiscal_period") or "").strip().upper()
        fiscal_year = str(
            entity_info.get("fiscal_year_focus") or entity_info.get("fiscal_year") or ""
        ).strip()

    q_token: str | None = None
    if is_tenk or fiscal_period == "FY":
        q_token = "Q4"
    elif fiscal_period in {"Q1", "Q2", "Q3", "Q4"}:
        q_token = fiscal_period

    if q_token is None:
        return None

    year_str: str | None = fiscal_year if re.fullmatch(r"20\d{2}", fiscal_year) else None
    if year_str is None:
        parsed = _parse_date(period_of_report)
        if parsed is not None:
            year_str = str(parsed.year)

    return f"{year_str}{q_token}" if year_str else None


def _detect_period_basis(
    periodic_obj: Any,
    income_md: str,
    cash_flow_md: str,
    *,
    form: str = "10-Q",
) -> tuple[str, str]:
    """Detect 3-month vs. 6M/9M/12M YTD cash flow period basis from filing metadata and tables.

    Returns ``(human_label, cash_flow_period_basis_code)``.
    """
    combined = f"{income_md}\n{cash_flow_md}".lower()
    period_str = str(getattr(periodic_obj, "period_of_report", "") or "")
    fiscal_period = ""

    fin = getattr(periodic_obj, "financials", None)
    xb = getattr(fin, "xb", None) if fin is not None else None
    entity_info = getattr(xb, "entity_info", None) if xb is not None else None
    if isinstance(entity_info, Mapping):
        fiscal_period = str(entity_info.get("fiscal_period") or "").upper()

    if form.strip().upper().startswith("10-K") or fiscal_period == "FY":
        return (
            (
                "Q4 / Full-Year (Form 10-K) — 12-Month Annual Income Statement & 12-Month "
                "Cash Flow Statement (IMPORTANT: Form 10-K reports full-year 12M figures; "
                "use matching 12M_YTD revenue in `revenue_ytd_millions` unless standalone "
                "Q4 schedules are explicitly disclosed in Exhibit 99.1)"
            ),
            "12M_YTD",
        )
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
        raw_item = _extract_item_text(tenq, "Part I", "Item 1") or _extract_item_text(
            tenq, "Part II", "Item 8"
        )
        if raw_item:
            heading_pattern = re.compile(
                r"(?im)^(?:#+\s*)?(Note\s+\d+[^\n]{0,140})$"
            )
            matches = list(heading_pattern.finditer(raw_item))
            for idx, match in enumerate(matches):
                title = match.group(1).strip()
                start = match.start()
                end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_item)
                body = raw_item[start:end].strip()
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


def _extract_mda_excerpt(
    periodic_obj: Any,
    max_chars: int = 12000,
    *,
    form: str = "10-Q",
) -> str:
    """Extract MD&A (Part I Item 2 for 10-Q; Part II Item 7 for 10-K)."""
    is_tenk = form.strip().upper().startswith("10-K")
    if is_tenk:
        raw_mda = _extract_item_text(periodic_obj, "Part II", "Item 7") or _extract_item_text(
            periodic_obj, "Part I", "Item 2"
        )
        missing_label = "Part II, Item 7 (MD&A) not available in parsed 10-K."
    else:
        raw_mda = _extract_item_text(periodic_obj, "Part I", "Item 2")
        missing_label = "Part I, Item 2 (MD&A) not available in parsed 10-Q."

    if not raw_mda:
        return f"[INFO] {missing_label}"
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


_EARNINGS_8K_ITEM_RE = re.compile(r"(?:^|\b)(?:item\s+)?2\.02(?:\b|$)", re.IGNORECASE)


def _is_earnings_release_8k(filing: Any) -> bool:
    """Return True only if ``filing`` is a Form 8-K covering Item 2.02 (e.g., 2.02 or 2.02 + 9.01)."""
    form = str(getattr(filing, "form", "") or "8-K").strip().upper()
    if form and not form.startswith("8-K"):
        return False
    items = _normalize_filing_items(getattr(filing, "items", None))
    if not items:
        return False
    return any(_EARNINGS_8K_ITEM_RE.search(item) for item in items)


def _filing_has_item_202(filing: Any) -> bool:
    """Backward-compatible alias for ``_is_earnings_release_8k``."""
    return _is_earnings_release_8k(filing)


def _extract_exhibit_99_1_text(eightk_filing: Any) -> str:
    """Extract Exhibit 99.1 earnings release text/tables strictly from an Item 2.02 8-K."""
    if not _is_earnings_release_8k(eightk_filing):
        logger.debug("Skipping non-earnings 8-K (missing Item 2.02).")
        return ""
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


def _get_filings_head(company: Any, form_name: str, limit: int = 10) -> list[Any]:
    """Safely fetch up to ``limit`` recent filings of ``form_name`` from an ``edgar.Company``."""
    try:
        filings = company.get_filings(form=form_name)
    except Exception as exc:  # noqa: BLE001
        logger.debug("get_filings(form=%s) failed: %s", form_name, exc)
        return []
    if not filings:
        return []
    try:
        return list(filings.head(limit))
    except AttributeError:
        try:
            return list(filings)[:limit]
        except TypeError:
            latest = filings.latest() if hasattr(filings, "latest") else None
            return [latest] if latest is not None else []


def _select_latest_periodic_filing(company: Any) -> tuple[Any, str]:
    """Select the most recent ``10-Q`` or ``10-K`` filing (using ``10-K`` for fiscal Q4)."""
    candidates: list[tuple[date, date, Any, str]] = []
    for form_name in ("10-Q", "10-K"):
        head_list = _get_filings_head(company, form_name, limit=1)
        latest = head_list[0] if head_list else None
        if latest is None:
            continue
        period_dt = _parse_date(getattr(latest, "period_of_report", None))
        filing_dt = _parse_date(getattr(latest, "filing_date", None))
        # Sort by period_of_report when available, falling back to filing_date
        primary_dt = period_dt or filing_dt or date.min
        secondary_dt = filing_dt or period_dt or date.min
        resolved_form = str(getattr(latest, "form", None) or form_name).strip()
        candidates.append((primary_dt, secondary_dt, latest, resolved_form))

    if not candidates:
        return None, ""

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, _, chosen_filing, chosen_form = candidates[0]
    return chosen_filing, chosen_form


def _get_recent_8ks(company: Any, limit: int = 50) -> list[Any]:
    """Fetch up to ``limit`` recent 8-K metadata entries, filtered strictly to Item 2.02 releases."""
    try:
        eightk_filings = company.get_filings(form="8-K")
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unable to query Form 8-K filings: %s", exc)
        return []
    if not eightk_filings:
        return []
    try:
        raw_8ks = list(eightk_filings.head(limit))
    except AttributeError:
        raw_8ks = list(eightk_filings)[:limit]
    return [filing for filing in raw_8ks if _is_earnings_release_8k(filing)]


def _check_pending_periodic_filing(
    periodic_filing: Any,
    periodic_form: str,
    recent_8ks: Sequence[Any],
) -> str | None:
    """Return a warning message if a newer Item 2.02 8-K lacks a filed 10-Q/10-K yet.

    Uses only filing metadata (``items``, ``filing_date``, ``period_of_report``,
    ``accession_no``) without downloading or parsing XBRL/exhibits.
    """
    periodic_filing_dt = _parse_date(getattr(periodic_filing, "filing_date", None))
    if periodic_filing_dt is None:
        return None

    newer_unfiled_8ks: list[tuple[date, Any]] = []
    for filing in recent_8ks:
        if not _is_earnings_release_8k(filing):
            continue
        filing_dt = _parse_date(getattr(filing, "filing_date", None))
        if filing_dt is not None and (filing_dt - periodic_filing_dt).days > 14:
            newer_unfiled_8ks.append((filing_dt, filing))

    if not newer_unfiled_8ks:
        return None

    newer_unfiled_8ks.sort(key=lambda pair: pair[0], reverse=True)
    newest_dt, newest_8k = newer_unfiled_8ks[0]
    newest_acc = str(
        getattr(newest_8k, "accession_no", None)
        or getattr(newest_8k, "accession_number", None)
        or ""
    ).strip()
    periodic_period_str = (
        _format_iso_date(getattr(periodic_filing, "period_of_report", None)) or "Unknown"
    )
    periodic_date_str = (
        _format_iso_date(getattr(periodic_filing, "filing_date", None)) or "Unknown"
    )
    return (
        f"Latest earnings release Form 8-K Item 2.02 (filed {newest_dt.isoformat()}, "
        f"accession {newest_acc or 'N/A'}) does not yet have a corresponding Form 10-Q "
        f"or Form 10-K filed on SEC EDGAR (most recent filed periodic report is Form "
        f"{periodic_form} for period {periodic_period_str}, filed {periodic_date_str}). "
        "Run terminated early to avoid mismatched quarters and LLM token usage — please "
        "try again once the corresponding 10-Q or 10-K has been filed."
    )


def _fetch_concurrent_8k_202(
    company: Any,
    periodic_filing: Any,
    max_chars: int = 16000,
    *,
    periodic_form: str = "10-Q",
    recent_8ks: Sequence[Any] | None = None,
) -> tuple[str, FilingAuditRecord | None, str | None]:
    """Find the same-quarter Item 2.02 8-K for ``periodic_filing``.

    Returns ``(formatted_8k_text, audit_record_or_none, pending_periodic_warning_or_none)``.
    """
    eightk_list = list(recent_8ks) if recent_8ks is not None else _get_recent_8ks(company)
    if not eightk_list:
        return "[INFO] No Form 8-K filings found.", None, None

    pending_warning = _check_pending_periodic_filing(periodic_filing, periodic_form, eightk_list)
    periodic_filing_dt = _parse_date(getattr(periodic_filing, "filing_date", None))
    periodic_period_dt = _parse_date(getattr(periodic_filing, "period_of_report", None))

    candidates: list[tuple[int, Any]] = []
    for filing in eightk_list:
        if not _is_earnings_release_8k(filing):
            continue
        filing_dt = _parse_date(getattr(filing, "filing_date", None))
        if periodic_filing_dt is not None and filing_dt is not None:
            signed_delta = (filing_dt - periodic_filing_dt).days
            if signed_delta > 14 or signed_delta < -45:
                continue
            if periodic_period_dt is not None and filing_dt < periodic_period_dt - timedelta(days=5):
                continue
            candidates.append((abs(signed_delta), filing))
        else:
            candidates.append((0, filing))

    if not candidates:
        return (
            (
                f"[INFO] No same-quarter Item 2.02 Form 8-K earnings release found for "
                f"{periodic_form} (within 45 days before / 14 days after filing date)."
            ),
            None,
            pending_warning,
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
            pending_warning,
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
        pending_warning,
    )


_NO_MATERIAL_RISK_CHANGE_RE = re.compile(
    r"no\s+material\s+changes?\s+(?:from|to|in)\s+(?:the\s+)?risk\s+factors",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'\[])")


def _is_no_material_changes_risk_boilerplate(text: str) -> bool:
    """Return True if 10-Q Item 1A merely states there were no material risk-factor changes."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return True
    return len(cleaned) < 500 and bool(_NO_MATERIAL_RISK_CHANGE_RE.search(cleaned))


def _normalize_section_paragraphs(text: str) -> list[str]:
    """Normalize SEC section text into clean paragraphs, collapsing soft line-wraps."""
    if not text or not text.strip():
        return []
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    raw_blocks = re.split(r"\n\s*\n", normalized)
    paragraphs: list[str] = []
    for block in raw_blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        # Drop pure page-number or Table-of-Contents noise lines.
        filtered = [
            line
            for line in lines
            if not re.fullmatch(r"(?:\d+|table\s+of\s+contents|page\s+\d+)", line, re.IGNORECASE)
        ]
        if not filtered:
            continue
        is_structured = any(
            line.startswith(("|", "- ", "* ", "• ", "#")) or re.match(r"^\d+[.)]\s", line)
            for line in filtered
        )
        if is_structured:
            for line in filtered:
                paragraphs.append(re.sub(r"[ \t]+", " ", line))
        else:
            joined = " ".join(filtered)
            paragraphs.append(re.sub(r"[ \t]+", " ", joined))
    return paragraphs


def _diff_paragraphs(
    prior_text: str,
    current_text: str,
    *,
    section_label: str,
    prior_label: str,
    current_label: str,
    added_only: bool = False,
    max_chars: int = 8000,
) -> str:
    """Compute a minimal paragraph/sentence redline between ``prior_text`` and ``current_text``.

    Uses Python's stdlib ``difflib`` (zero LLM calls). When ``added_only=True`` (used
    for 10-Q Part II Item 1A Risk Factors), only newly added or modified risk-factor
    paragraphs in the current filing are emitted so omitted 10-K risks are ignored.
    """
    prior_paras = _normalize_section_paragraphs(prior_text)
    curr_paras = _normalize_section_paragraphs(current_text)
    if prior_paras == curr_paras:
        return ""

    hunks: list[str] = []
    matcher = difflib.SequenceMatcher(None, prior_paras, curr_paras)

    if added_only:
        for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
            if tag in {"insert", "replace"}:
                for para in curr_paras[j1:j2]:
                    hunks.append(f"[ADDED] + {para}")
        if not hunks:
            return ""
        header = f"### Section: {section_label} (New Items Only | {current_label} vs. {prior_label})"
        body = "\n\n".join(hunks)
        if len(body) > max_chars:
            body = body[:max_chars].rsplit("\n", 1)[0].strip() + "\n[Diff Truncated]"
        return f"{header}\n{body}"

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag == "insert":
            for para in curr_paras[j1:j2]:
                hunks.append(f"[ADDED] + {para}")
        elif tag == "delete":
            for para in prior_paras[i1:i2]:
                hunks.append(f"[REMOVED] - {para}")
        elif tag == "replace":
            prior_block = prior_paras[i1:i2]
            curr_block = curr_paras[j1:j2]
            # Refine multi-sentence edits down to changed sentences to minimize tokens.
            if len(prior_block) == 1 and len(curr_block) == 1:
                p_sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(prior_block[0]) if s.strip()]
                c_sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(curr_block[0]) if s.strip()]
                if len(p_sents) > 1 or len(c_sents) > 1:
                    sent_diff = [
                        line
                        for line in difflib.unified_diff(
                            p_sents,
                            c_sents,
                            fromfile=prior_label,
                            tofile=current_label,
                            n=1,
                            lineterm="",
                        )
                        if not line.startswith(("---", "+++"))
                    ]
                    if sent_diff:
                        hunks.append("[MODIFIED]\n" + "\n".join(sent_diff))
                        continue
            for para in prior_block:
                hunks.append(f"[MODIFIED -] - {para}")
            for para in curr_block:
                hunks.append(f"[MODIFIED +] + {para}")

    if not hunks:
        return ""
    header = f"### Section: {section_label} ({current_label} vs. {prior_label})"
    body = "\n\n".join(hunks)
    if len(body) > max_chars:
        body = body[:max_chars].rsplit("\n", 1)[0].strip() + "\n[Diff Truncated]"
    return f"{header}\n{body}"


def _extract_filing_diff_sections(periodic_obj: Any, *, form: str) -> dict[str, tuple[str, str]]:
    """Extract normalized raw section texts used for deterministic redline comparisons.

    Returns a mapping ``section_key -> (human_section_label, raw_text)``.
    """
    is_tenk = form.strip().upper().startswith("10-K")
    sections: dict[str, tuple[str, str]] = {}

    if is_tenk:
        risk_text = _extract_item_text(periodic_obj, "Part I", "Item 1A")
        if risk_text:
            sections["risk_factors"] = ("Part I, Item 1A — Risk Factors", risk_text)
        mda_raw = _extract_item_text(periodic_obj, "Part II", "Item 7") or _extract_item_text(
            periodic_obj, "Part I", "Item 2"
        )
        if mda_raw:
            sections["mda"] = ("Part II, Item 7 — MD&A & Critical Accounting Estimates", mda_raw)
    else:
        risk_text = _extract_item_text(periodic_obj, "Part II", "Item 1A") or _extract_item_text(
            periodic_obj, "Part I", "Item 1A"
        )
        if risk_text and not _is_no_material_changes_risk_boilerplate(risk_text):
            sections["risk_factors"] = ("Part II, Item 1A — Risk Factors (New/Updated)", risk_text)
        mda_raw = _extract_item_text(periodic_obj, "Part I", "Item 2")
        if mda_raw:
            sections["mda"] = ("Part I, Item 2 — MD&A", mda_raw)

    notes_dict = extract_targeted_footnotes(periodic_obj, topics=DEFAULT_DIFF_FOOTNOTE_TOPICS)
    for topic_key, formatted_note in notes_dict.items():
        # Strip synthetic topic header prefix so footnote renumbering does not cause fake diffs.
        lines = formatted_note.splitlines()
        title_line = lines[0] if lines else topic_key
        clean_title = re.sub(r"^###\s*Footnote\s*\[[^\]]+\]:\s*", "", title_line).strip()
        body_text = "\n".join(lines[1:]).strip() if len(lines) > 1 else formatted_note
        spec = FOOTNOTE_TOPIC_REGISTRY.get(topic_key)
        label_prefix = spec.label if spec is not None else topic_key.replace("_", " ").title()
        sections[f"footnote:{topic_key}"] = (f"Footnote ({label_prefix}) — {clean_title}", body_text)

    return sections


def _filing_identity_key(filing: Any) -> tuple[str, str, str]:
    """Return a deduplication key ``(accession, form, filing_date)`` for a filing."""
    acc = str(
        getattr(filing, "accession_no", None) or getattr(filing, "accession_number", None) or ""
    ).strip()
    form = str(getattr(filing, "form", None) or "").strip().upper()
    fdate = _format_iso_date(getattr(filing, "filing_date", None)) or ""
    return acc, form, fdate


def _filing_sort_key(filing: Any) -> tuple[date, date]:
    """Sort periodic filings newest-first by period_of_report then filing_date."""
    period_dt = _parse_date(getattr(filing, "period_of_report", None))
    filing_dt = _parse_date(getattr(filing, "filing_date", None))
    return (period_dt or filing_dt or date.min, filing_dt or period_dt or date.min)


def _format_short_filing_label(filing: Any, form_override: str | None = None) -> str:
    """Return a compact label like ``10-Q (Period 2026-06-30, Filed 2026-08-01)``."""
    form = str(form_override or getattr(filing, "form", None) or "").strip() or "Filing"
    period = _format_iso_date(getattr(filing, "period_of_report", None)) or "Unknown"
    fdate = _format_iso_date(getattr(filing, "filing_date", None)) or "Unknown"
    return f"{form} (Period {period}, Filed {fdate})"


def build_live_filing_diff_packet(
    company: Any,
    ticker: str,
    latest_filing: Any,
    latest_form: str,
    latest_obj: Any,
    *,
    max_total_chars: int = 30000,
    current_sections: dict[str, tuple[str, str]] | None = None,
    edgar_mod: Any | None = None,
) -> dict[str, Any]:
    """Build deterministic stdlib ``difflib`` redlines against prior 10-Q / 10-K filings.

    Filing selection rules:
      - When the latest filing is a **10-K**: Risk Factors (Item 1A) compare against the
        prior-year **10-K** (since 10-Qs omit unchanged Risk Factors). MD&A and footnotes
        compare against whichever prior periodic filing (**latest 10-Q** or **prior 10-K**)
        has the most recent version of that section.
      - When the latest filing is a **10-Q**: Item 1A includes **only newly added** risk
        factors (ignoring boilerplate *"no material changes"* notices and omitted 10-K risks).
        MD&A and footnotes compare against the most recent prior filing (prior 10-Q or
        latest 10-K) containing that section.
    """
    normalized_ticker = ticker.strip().upper()
    if current_sections is None:
        if latest_obj is None:
            return {"filing_diff_text": "", "compared_filings": [], "current_filing_label": ""}
        current_sections = _extract_filing_diff_sections(latest_obj, form=latest_form)
    latest_obj = None
    if not current_sections:
        return {"filing_diff_text": "", "compared_filings": [], "current_filing_label": ""}

    current_label = _format_short_filing_label(latest_filing, form_override=latest_form)
    current_key = _filing_identity_key(latest_filing)
    is_tenk = latest_form.strip().upper().startswith("10-K")

    tenqs = [
        f
        for f in _get_filings_head(company, "10-Q", limit=4)
        if f is not latest_filing and _filing_identity_key(f) != current_key
    ]
    tenks = [
        f
        for f in _get_filings_head(company, "10-K", limit=4)
        if f is not latest_filing and _filing_identity_key(f) != current_key
    ]
    tenqs.sort(key=_filing_sort_key, reverse=True)
    tenks.sort(key=_filing_sort_key, reverse=True)

    prior_10q = tenqs[0] if tenqs else None
    prior_10k = tenks[0] if tenks else None

    candidate_priors: list[tuple[Any, str]] = []
    if prior_10q is not None:
        candidate_priors.append((prior_10q, str(getattr(prior_10q, "form", None) or "10-Q")))
    if prior_10k is not None:
        candidate_priors.append((prior_10k, str(getattr(prior_10k, "form", None) or "10-K")))
    candidate_priors.sort(key=lambda item: _filing_sort_key(item[0]), reverse=True)

    if not candidate_priors:
        return {
            "filing_diff_text": "",
            "compared_filings": [],
            "compared_source_filings": [],
            "current_filing_label": current_label,
        }

    # Lazily parse only needed prior filings once.
    parsed_cache: dict[tuple[str, str, str], tuple[str, dict[str, tuple[str, str]]]] = {}

    def _get_prior_sections(filing: Any, form_str: str) -> tuple[str, dict[str, tuple[str, str]]]:
        key = _filing_identity_key(filing)
        if key in parsed_cache:
            return parsed_cache[key]
        label = _format_short_filing_label(filing, form_override=form_str)
        obj: Any = None
        try:
            obj = filing.obj()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed parsing prior %s for diffing: %s", form_str, exc)
            obj = None
        secs = _extract_filing_diff_sections(obj, form=form_str) if obj is not None else {}
        del obj
        _clear_edgar_runtime_caches(edgar_mod, filing)
        parsed_cache[key] = (label, secs)
        return label, secs

    diff_blocks: list[str] = []
    compared_labels: list[str] = []
    compared_records: list[FilingAuditRecord] = []
    compared_keys: set[tuple[str, str, str]] = set()

    def _record_compared(filing: Any, form_str: str, label: str) -> None:
        if label not in compared_labels:
            compared_labels.append(label)
        key = _filing_identity_key(filing)
        if key not in compared_keys:
            compared_keys.add(key)
            compared_records.append(
                _build_filing_audit_record(
                    filing,
                    description="Prior periodic filing compared for redline diffs",
                    form_override=form_str,
                )
            )

    # 1. Item 1A Risk Factors
    if "risk_factors" in current_sections:
        curr_sec_label, curr_risk_text = current_sections["risk_factors"]
        if is_tenk:
            # 10-K Risk Factors compare strictly against prior year's 10-K.
            if prior_10k is not None:
                p_form = str(getattr(prior_10k, "form", None) or "10-K")
                p_label, p_secs = _get_prior_sections(prior_10k, p_form)
                if "risk_factors" in p_secs:
                    _record_compared(prior_10k, p_form, p_label)
                    rf_diff = _diff_paragraphs(
                        p_secs["risk_factors"][1],
                        curr_risk_text,
                        section_label=curr_sec_label,
                        prior_label=p_label,
                        current_label=current_label,
                        added_only=False,
                    )
                    if rf_diff:
                        diff_blocks.append(rf_diff)
                elif p_secs:
                    _record_compared(prior_10k, p_form, p_label)
                    diff_blocks.append(
                        f"### Section: {curr_sec_label} ([NEW SECTION] | {current_label} vs. {p_label})\n"
                        f"[ADDED] + {curr_risk_text[:4000]}"
                    )
        else:
            # 10-Q Risk Factors: include ONLY newly added items relative to most recent prior Item 1A.
            prior_rf_text = ""
            prior_rf_label = ""
            for p_filing, p_form in candidate_priors:
                p_label, p_secs = _get_prior_sections(p_filing, p_form)
                if "risk_factors" in p_secs:
                    prior_rf_text = p_secs["risk_factors"][1]
                    prior_rf_label = p_label
                    _record_compared(p_filing, p_form, p_label)
                    break
            if prior_rf_text:
                rf_diff = _diff_paragraphs(
                    prior_rf_text,
                    curr_risk_text,
                    section_label=curr_sec_label,
                    prior_label=prior_rf_label,
                    current_label=current_label,
                    added_only=True,
                )
                if rf_diff:
                    diff_blocks.append(rf_diff)
            else:
                diff_blocks.append(
                    f"### Section: {curr_sec_label} (New 10-Q Risk Disclosures | {current_label})\n"
                    f"[ADDED] + {curr_risk_text[:5000]}"
                )

    # 2. MD&A and Footnotes (compare against most recent prior filing containing that section)
    for sec_key, (curr_sec_label, curr_sec_text) in current_sections.items():
        if sec_key == "risk_factors":
            continue
        matched_prior = False
        parsed_priors: list[tuple[Any, str, str]] = []
        for p_filing, p_form in candidate_priors:
            p_label, p_secs = _get_prior_sections(p_filing, p_form)
            if p_secs:
                parsed_priors.append((p_filing, p_form, p_label))
            if sec_key in p_secs:
                matched_prior = True
                _record_compared(p_filing, p_form, p_label)
                sec_diff = _diff_paragraphs(
                    p_secs[sec_key][1],
                    curr_sec_text,
                    section_label=curr_sec_label,
                    prior_label=p_label,
                    current_label=current_label,
                    added_only=False,
                )
                if sec_diff:
                    diff_blocks.append(sec_diff)
                break

        if not matched_prior and parsed_priors and sec_key.startswith("footnote:"):
            for p_filing, p_form, p_label in parsed_priors:
                _record_compared(p_filing, p_form, p_label)
            snippet = "\n".join(_normalize_section_paragraphs(curr_sec_text))[:5000]
            diff_blocks.append(
                f"### Section: {curr_sec_label} ([NEW FOOTNOTE] | {current_label})\n"
                f"[ADDED] + {snippet}"
            )

    # 3. Check for stealth deletions of footnotes present in the prior same-form filing
    same_form_prior = prior_10k if is_tenk else prior_10q
    if same_form_prior is not None:
        sf_form = str(getattr(same_form_prior, "form", None) or ("10-K" if is_tenk else "10-Q"))
        sf_label, sf_secs = _get_prior_sections(same_form_prior, sf_form)
        if sf_secs:
            _record_compared(same_form_prior, sf_form, sf_label)
        for p_key, (p_sec_label, p_sec_text) in sf_secs.items():
            if p_key.startswith("footnote:") and p_key not in current_sections:
                snippet = "\n".join(_normalize_section_paragraphs(p_sec_text))[:1500]
                diff_blocks.append(
                    f"### Section: {p_sec_label} ([REMOVED FOOTNOTE] | {current_label} vs. {sf_label})\n"
                    f"[REMOVED] - Footnote present in {sf_label} is absent from {current_label}. "
                    f"Prior excerpt:\n{snippet}"
                )

    if not diff_blocks:
        return {
            "filing_diff_text": "",
            "compared_filings": compared_labels,
            "compared_source_filings": compared_records,
            "current_filing_label": current_label,
        }

    compared_header = "; ".join(compared_labels) if compared_labels else "None"
    header = (
        f"# {normalized_ticker} — Deterministic SEC Filing Redline Diffs\n"
        f"**Current Filing:** {current_label}\n"
        f"**Compared Prior Filings:** {compared_header}"
    )
    combined = f"{header}\n\n" + "\n\n---\n\n".join(diff_blocks)
    if len(combined) > max_total_chars:
        combined = combined[:max_total_chars].rsplit("\n", 1)[0].strip() + "\n\n[Diff Packet Truncated]"

    return {
        "filing_diff_text": combined,
        "compared_filings": compared_labels,
        "compared_source_filings": compared_records,
        "current_filing_label": current_label,
    }


def load_live_edgar_packet(
    ticker: str,
    *,
    footnote_topics: Sequence[str] | None = None,
    extra_footnote_keywords: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Fetch the latest 10-Q or 10-K, targeted footnotes, MD&A, and same-quarter 8-K 2.02.

    Raises ``PendingPeriodicFilingError`` before parsing statements, footnotes, or
    exhibits if a newer Item 2.02 Form 8-K exists whose corresponding 10-Q/10-K has
    not been filed on SEC EDGAR yet.
    """
    normalized_ticker = ticker.strip().upper()
    if not normalized_ticker:
        raise ValueError("Ticker symbol must be a non-empty string.")

    configure_edgar_identity()
    edgar = _import_edgar()

    company = edgar.Company(normalized_ticker)
    periodic_filing, periodic_form = _select_latest_periodic_filing(company)
    if periodic_filing is None:
        raise FileNotFoundError(
            f"No Form 10-Q or Form 10-K filings found on SEC EDGAR for ticker '{normalized_ticker}'."
        )

    recent_8ks = _get_recent_8ks(company)
    pending_warning = _check_pending_periodic_filing(periodic_filing, periodic_form, recent_8ks)
    if pending_warning is not None:
        logger.warning("%s", pending_warning)
        raise PendingPeriodicFilingError(pending_warning)

    is_tenk = periodic_form.upper().startswith("10-K")
    report_desc = "Primary annual report" if is_tenk else "Primary quarterly report"

    periodic_obj = periodic_filing.obj()
    if periodic_obj is None:
        raw_text = _render_statement(periodic_filing)
        period_of_report = _format_iso_date(getattr(periodic_filing, "period_of_report", None)) or ""
        filing_date = _format_iso_date(getattr(periodic_filing, "filing_date", None)) or ""
        fallback_record = _build_filing_audit_record(
            periodic_filing,
            description=f"{report_desc} (raw fallback)",
            form_override=periodic_form,
            period_override=period_of_report or None,
        )
        concurrent_8k_block, eightk_record, _ = _fetch_concurrent_8k_202(
            company, periodic_filing, periodic_form=periodic_form, recent_8ks=recent_8ks
        )
        source_filings = [fallback_record]
        if eightk_record is not None:
            source_filings.append(eightk_record)
        provenance_block = _format_provenance_block(source_filings)
        return {
            "filing_text": (
                f"# {normalized_ticker} Latest {periodic_form} (Raw Fallback)\n\n"
                f"{provenance_block}\n\n{raw_text}\n\n---\n\n"
                f"## Same-Quarter Form 8-K (Item 2.02) — Exhibit 99.1 Earnings Release\n\n"
                f"{concurrent_8k_block}"
            ),
            "filing_diff_text": "",
            "compared_filings": [],
            "compared_source_filings": [],
            "source_filings": source_filings,
            "warnings": [],
            "ticker": normalized_ticker,
            "period_of_report": period_of_report,
            "filing_date": filing_date,
            "fiscal_quarter": _derive_fiscal_quarter(None, period_of_report, is_tenk=is_tenk),
            "period_basis": "Raw fallback — verify 3M vs. YTD/12M cash flow columns",
            "cash_flow_period_basis": "12M_YTD" if is_tenk else "UNKNOWN",
        }

    financials = getattr(periodic_obj, "financials", None)
    income_stmt = (
        financials.income_statement()
        if financials is not None
        else getattr(periodic_obj, "income_statement", None)
    )
    balance_stmt = (
        financials.balance_sheet()
        if financials is not None
        else getattr(periodic_obj, "balance_sheet", None)
    )
    cash_flow_stmt = (
        financials.cash_flow_statement()
        if financials is not None
        else getattr(periodic_obj, "cash_flow_statement", None)
    )

    income_md = _render_statement(income_stmt)
    balance_md = _render_statement(balance_stmt)
    cash_flow_stmt_md = _render_statement(cash_flow_stmt)

    if not any([income_md, balance_md, cash_flow_stmt_md]):
        item_fallback = (
            (
                _extract_item_text(periodic_obj, "Part II", "Item 8")
                if is_tenk
                else _extract_item_text(periodic_obj, "Part I", "Item 1")
            )
            or _render_statement(periodic_filing)
        )
        statements_block = f"### Raw Financial Statements Fallback\n{item_fallback[:16000]}"
    else:
        statements_block = (
            f"### Consolidated Statements of Operations\n{income_md or '[Unavailable]'}\n\n"
            f"### Consolidated Balance Sheets\n{balance_md or '[Unavailable]'}\n\n"
            f"### Consolidated Statements of Cash Flows\n{cash_flow_stmt_md or '[Unavailable]'}"
        )

    period_of_report = (
        _format_iso_date(getattr(periodic_obj, "period_of_report", None))
        or _format_iso_date(getattr(periodic_filing, "period_of_report", None))
        or ""
    )
    filing_date = (
        _format_iso_date(getattr(periodic_obj, "filing_date", None))
        or _format_iso_date(getattr(periodic_filing, "filing_date", None))
        or ""
    )
    company_name = str(
        getattr(periodic_obj, "company", "") or getattr(company, "name", "") or normalized_ticker
    )

    period_basis_label, cf_basis_code = _detect_period_basis(
        periodic_obj, income_md, cash_flow_stmt_md, form=periodic_form
    )
    fiscal_quarter = _derive_fiscal_quarter(periodic_obj, period_of_report, is_tenk=is_tenk)

    footnotes_dict = extract_targeted_footnotes(
        periodic_obj,
        topics=footnote_topics,
        extra_keywords=extra_footnote_keywords,
    )
    footnotes_block = (
        "\n\n".join(footnotes_dict.values())
        if footnotes_dict
        else "[INFO] No targeted footnotes matched the active footnote registry."
    )

    mda_block = _extract_mda_excerpt(periodic_obj, form=periodic_form)
    mda_heading = (
        "## Part II, Item 7 — Management's Discussion & Analysis (MD&A)"
        if is_tenk
        else "## Part I, Item 2 — Management's Discussion & Analysis (MD&A)"
    )
    current_sections = _extract_filing_diff_sections(periodic_obj, form=periodic_form)
    concurrent_8k_block, eightk_record, _ = _fetch_concurrent_8k_202(
        company, periodic_filing, periodic_form=periodic_form, recent_8ks=recent_8ks
    )

    # Release parsed current filing trees before loading prior filings so at most
    # one parsed periodic XBRL/HTML object is resident in memory at a time.
    del (
        financials,
        income_stmt,
        balance_stmt,
        cash_flow_stmt,
        footnotes_dict,
        periodic_obj,
        recent_8ks,
    )
    _clear_edgar_runtime_caches(edgar, periodic_filing)

    diff_packet = build_live_filing_diff_packet(
        company,
        normalized_ticker,
        periodic_filing,
        periodic_form,
        None,
        current_sections=current_sections,
        edgar_mod=edgar,
    )
    del current_sections, company
    _clear_edgar_runtime_caches(edgar, periodic_filing)

    periodic_record = _build_filing_audit_record(
        periodic_filing,
        description=report_desc,
        form_override=periodic_form,
        period_override=period_of_report or None,
    )
    source_filings: list[FilingAuditRecord] = [periodic_record]
    if eightk_record is not None:
        source_filings.append(eightk_record)

    provenance_block = _format_provenance_block(source_filings)

    header_lines = [
        (
            f"**Form:** {periodic_form} | "
            f"**Period of Report:** {period_of_report or 'Unknown'} | "
            f"**Filed:** {filing_date or 'Unknown'}\n"
            f"**Period Basis:** {period_basis_label}\n"
            f"**`cash_flow_period_basis`:** `{cf_basis_code}`"
        ),
        provenance_block,
    ]

    sections = [
        f"# {company_name} ({normalized_ticker}) — Live SEC EDGAR Research Packet",
        *header_lines,
        f"## Primary Financial Statements\n\n{statements_block}",
        f"## Targeted Accounting Footnotes\n\n{footnotes_block}",
        f"{mda_heading}\n\n{mda_block}",
        f"## Same-Quarter Form 8-K (Item 2.02) — Exhibit 99.1 Earnings Release\n\n{concurrent_8k_block}",
    ]

    return {
        "filing_text": "\n\n---\n\n".join(sections),
        "filing_diff_text": diff_packet["filing_diff_text"],
        "compared_filings": diff_packet["compared_filings"],
        "compared_source_filings": diff_packet.get("compared_source_filings", []),
        "source_filings": source_filings,
        "warnings": [],
        "ticker": normalized_ticker,
        "period_of_report": period_of_report,
        "filing_date": filing_date,
        "fiscal_quarter": fiscal_quarter,
        "period_basis": period_basis_label,
        "cash_flow_period_basis": cf_basis_code,
    }


def _serialize_packet_payload(packet: Mapping[str, Any]) -> dict[str, Any]:
    """Convert ``load_live_edgar_packet`` output into JSON-safe primitives."""
    serialized: dict[str, Any] = dict(packet)
    for key in ("source_filings", "compared_source_filings"):
        records = packet.get(key) or []
        serialized[key] = [
            rec.model_dump(mode="json") if isinstance(rec, FilingAuditRecord) else rec
            for rec in records
        ]
    return serialized


def _deserialize_packet_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Restore ``FilingAuditRecord`` instances in a deserialized EDGAR packet."""
    packet: dict[str, Any] = dict(payload)
    for key in ("source_filings", "compared_source_filings"):
        records = payload.get(key) or []
        packet[key] = [FilingAuditRecord.model_validate(rec) for rec in records]
    return packet


def load_live_edgar_packet_subprocess(
    ticker: str,
    *,
    footnote_topics: Sequence[str] | None = None,
    extra_footnote_keywords: Mapping[str, Sequence[str]] | None = None,
    cancel_event: threading.Event | None = None,
    on_log_line: Callable[[str], None] | None = None,
    timeout_seconds: float = 180.0,
) -> dict[str, Any]:
    """Run ``load_live_edgar_packet`` in a short-lived worker subprocess.

    Ensures all ``edgartools``, PyArrow/Pandas, and lxml C-heap pages are
    returned immediately to the OS when the worker exits.
    """
    if cancel_event is not None and cancel_event.is_set():
        raise ResearchCancelledError("Research run aborted by user.")

    request_payload = json.dumps(
        {
            "ticker": ticker,
            "footnote_topics": list(footnote_topics) if footnote_topics is not None else None,
            "extra_footnote_keywords": (
                {str(k): list(v) for k, v in extra_footnote_keywords.items()}
                if extra_footnote_keywords is not None
                else None
            ),
        }
    )

    with tempfile.TemporaryDirectory(prefix="edgar_worker_") as tmp_dir:
        output_path = Path(tmp_dir) / "packet.json"
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "research_agent.edgar_loader",
                "--output",
                str(output_path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdin is not None
        proc.stdin.write(request_payload)
        proc.stdin.close()

        log_queue: queue.Queue[str | None] = queue.Queue()

        def _reader() -> None:
            assert proc.stdout is not None
            try:
                for raw_line in proc.stdout:
                    cleaned = raw_line.rstrip("\r\n")
                    if cleaned:
                        log_queue.put(cleaned)
            finally:
                log_queue.put(None)

        reader_thread = threading.Thread(target=_reader, daemon=True)
        reader_thread.start()

        deadline = time.monotonic() + timeout_seconds
        reader_done = False

        def _drain_logs() -> None:
            nonlocal reader_done
            while True:
                try:
                    line = log_queue.get_nowait()
                except queue.Empty:
                    break
                if line is None:
                    reader_done = True
                    break
                if on_log_line is not None:
                    on_log_line(line)

        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
                raise ResearchCancelledError("Research run aborted by user.")
            if time.monotonic() > deadline:
                proc.kill()
                proc.wait(timeout=2.0)
                raise TimeoutError(
                    f"SEC EDGAR worker timed out after {timeout_seconds:.0f}s for '{ticker}'."
                )
            _drain_logs()
            time.sleep(0.1)

        reader_thread.join(timeout=2.0)
        _drain_logs()

        if not reader_done:
            _drain_logs()

        if not output_path.is_file():
            raise RuntimeError(
                f"SEC EDGAR worker exited with status {proc.returncode} without producing output."
            )

        envelope = json.loads(output_path.read_text(encoding="utf-8"))

    status = envelope.get("status")
    if status == "pending_periodic_filing":
        raise PendingPeriodicFilingError(str(envelope.get("message") or ""))
    if status == "error":
        err_type = envelope.get("error_type")
        err_msg = str(envelope.get("error") or "Unknown SEC EDGAR worker error")
        if err_type == "FileNotFoundError":
            raise FileNotFoundError(err_msg)
        if err_type == "ValueError":
            raise ValueError(err_msg)
        raise RuntimeError(err_msg)
    if status != "ok" or not isinstance(envelope.get("packet"), dict):
        raise RuntimeError(f"Unexpected SEC EDGAR worker response: {envelope}")

    return _deserialize_packet_payload(envelope["packet"])


def _run_subprocess_cli() -> int:
    """CLI entrypoint used by ``load_live_edgar_packet_subprocess``."""
    import argparse

    parser = argparse.ArgumentParser(description="Isolated SEC EDGAR ingestion worker")
    parser.add_argument("--output", required=True, help="Path to write JSON packet envelope")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(name)s | %(message)s",
        stream=sys.stderr,
    )
    output_path = Path(args.output)
    request = json.loads(sys.stdin.read() or "{}")

    try:
        packet = load_live_edgar_packet(
            str(request.get("ticker") or ""),
            footnote_topics=request.get("footnote_topics"),
            extra_footnote_keywords=request.get("extra_footnote_keywords"),
        )
        envelope: dict[str, Any] = {
            "status": "ok",
            "packet": _serialize_packet_payload(packet),
        }
    except PendingPeriodicFilingError as exc:
        envelope = {
            "status": "pending_periodic_filing",
            "message": str(exc),
        }
    except Exception as exc:  # noqa: BLE001
        envelope = {
            "status": "error",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }

    output_path.write_text(json.dumps(envelope), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_subprocess_cli())
