"""Lightweight NiceGUI web interface for the Quarterly Investment Research Memo Generation Agent."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import gc
import io
import json
import logging
import os
import re
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from nicegui import Client, run, ui
from nicegui.events import UploadEventArguments
from pydantic import BaseModel

from research_agent.graph import run_research
from research_agent.llm_client import DEFAULT_MODEL_NAME, ResearchCancelledError
from research_agent.schemas import InvestmentMemo, NormalizedFinancials, ResearchState
from research_agent.tools import has_local_fixture

load_dotenv(".env", override=False)

ui.markdown.default_extras = {
    "fenced-code-blocks": None,
    "tables": None,
    "middle-word-em": False,
}

ALLOWED_TRANSCRIPT_EXTENSIONS: tuple[str, ...] = (".md", ".txt")
SAMPLE_MODE_LABEL = "Sample Company (Demo)"
LIVE_MODE_LABEL = "Live SEC EDGAR Ticker"
SAMPLE_COMPANIES: dict[str, str] = {
    "ACME": "ACME — Acme Cloud Systems (Demo)",
    "WIDG": "WIDG — Widget Cloud Co. (Demo)",
}
FIXTURE_TICKERS: tuple[str, ...] = tuple(SAMPLE_COMPANIES.keys())
CONSOLE_LOG_MAX_LINES = 500
DEFAULT_IDLE_DISCONNECT_SECONDS = 900
DEFAULT_RECONNECT_TIMEOUT_SECONDS = 200.0
_IGNORED_LOG_PREFIXES: tuple[str, ...] = (
    "nicegui",
    "uvicorn",
    "websockets",
    "watchfiles",
    "engineio",
    "socketio",
)
_CONSOLE_CAPTURE_LOGGERS: tuple[str, ...] = ("research_agent", "edgar", "httpx", "openai")
_TICKER_PATTERN = re.compile(r"^[A-Z0-9.\-]{1,10}$")


def decode_transcript_upload(filename: str, raw_bytes: bytes) -> tuple[str, str]:
    """Validate and decode an uploaded ``.md`` or ``.txt`` transcript in memory."""
    clean_name = Path(filename or "").name.strip()
    if not clean_name:
        raise ValueError("Uploaded file must have a valid filename.")

    suffix = Path(clean_name).suffix.lower()
    if suffix not in ALLOWED_TRANSCRIPT_EXTENSIONS:
        allowed = ", ".join(ALLOWED_TRANSCRIPT_EXTENSIONS)
        raise ValueError(
            f"Unsupported transcript file extension '{suffix or '<none>'}' for "
            f"'{clean_name}'. Only {allowed} files are accepted."
        )

    try:
        decoded = raw_bytes.decode("utf-8").lstrip("\ufeff").strip()
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"Could not decode '{clean_name}' as valid UTF-8 text: {exc}"
        ) from exc

    if not decoded:
        raise ValueError(f"Uploaded transcript '{clean_name}' is empty.")

    return clean_name, decoded


def is_sample_mode(source_mode: str) -> bool:
    """Return True if ``source_mode`` selects a built-in sample company."""
    mode = source_mode.strip().lower()
    return mode.startswith(("sample", "fixture"))


def resolve_target_ticker(
    source_mode: str,
    sample_ticker: str | None,
    live_ticker: str | None,
) -> str:
    """Normalize and validate the target equity ticker from UI controls."""
    if is_sample_mode(source_mode):
        selected = (sample_ticker or "").strip().upper()
        if selected not in FIXTURE_TICKERS:
            raise ValueError(
                f"Unknown sample company '{selected}'. Choose one of {FIXTURE_TICKERS}."
            )
        return selected

    cleaned = (live_ticker or "").strip().upper()
    if not cleaned:
        raise ValueError("Please enter a ticker symbol for Live SEC EDGAR lookup.")
    if not _TICKER_PATTERN.fullmatch(cleaned):
        raise ValueError(
            f"Invalid ticker symbol '{cleaned}'. Use 1-10 alphanumeric characters "
            "(optionally '.' or '-')."
        )
    return cleaned


def build_run_research_kwargs(
    source_mode: str,
    thesis_value: str | None,
    uploaded_transcript: str | None,
) -> dict[str, str | None]:
    """Build ``thesis_text``, ``transcript_text``, and ``transcript_provider`` kwargs.

    - In Sample Company mode, ignores any stale thesis text or uploaded
      transcript retained from an earlier Live SEC EDGAR selection so built-in
      sample data is always used.
    - In Live SEC EDGAR mode, defaults ``transcript_provider`` to
      ``TRANSCRIPT_PROVIDER`` or ``'alpha_vantage'`` so the app attempts to
      retrieve the latest earnings transcript automatically when none is
      uploaded.
    """
    if is_sample_mode(source_mode):
        return {
            "thesis_text": None,
            "transcript_text": None,
            "transcript_provider": None,
        }
    configured_provider = (
        os.getenv("TRANSCRIPT_PROVIDER") or "alpha_vantage"
    ).strip() or "alpha_vantage"
    return {
        "thesis_text": (thesis_value or "").strip() or None,
        "transcript_text": uploaded_transcript,
        "transcript_provider": configured_provider,
    }


def _to_jsonable(value: Any) -> Any:
    """Convert Pydantic models and nested structures into JSON-serializable objects."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    return value


def serialize_research_state(state: ResearchState) -> str:
    """Serialize a ``ResearchState`` dict into pretty-printed JSON."""
    return json.dumps(_to_jsonable(dict(state)), indent=2)


def resolve_reload_enabled() -> bool:
    """Enable NiceGUI/Uvicorn auto-reload locally while disabling it on Render or Cloud Run."""
    explicit = os.getenv("NICEGUI_RELOAD")
    if explicit is not None and explicit.strip():
        normalized = explicit.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    if os.getenv("RENDER", "").strip().lower() in {"1", "true", "yes"}:
        return False
    return not any(
        bool((os.getenv(var) or "").strip())
        for var in ("RENDER_SERVICE_ID", "RENDER_INSTANCE_ID", "K_SERVICE", "K_REVISION", "K_CONFIGURATION")
    )


def resolve_idle_disconnect_seconds() -> int:
    """Return client inactivity timeout in seconds (default 900s / 15m; <=0 disables)."""
    raw = os.getenv("IDLE_DISCONNECT_SECONDS")
    if raw is None or not raw.strip():
        return DEFAULT_IDLE_DISCONNECT_SECONDS
    try:
        parsed = int(raw.strip())
    except ValueError:
        return DEFAULT_IDLE_DISCONNECT_SECONDS
    return max(0, parsed)


def resolve_reconnect_timeout_seconds() -> float:
    """Return NiceGUI server reconnect wait window in seconds (default 200.0s)."""
    raw = os.getenv("RECONNECT_TIMEOUT_SECONDS")
    if raw is None or not raw.strip():
        return DEFAULT_RECONNECT_TIMEOUT_SECONDS
    try:
        parsed = float(raw.strip())
    except ValueError:
        return DEFAULT_RECONNECT_TIMEOUT_SECONDS
    return max(0.0, parsed)


def build_idle_disconnect_script(timeout_seconds: int) -> str:
    """Build browser JS that closes NiceGUI's WebSocket after ``timeout_seconds`` idle.

    Disables Socket.IO auto-reconnection when triggered so left-open browser tabs
    stop sending keepalives and let serverless containers (e.g. Cloud Run) scale to zero.
    Pauses disconnection while a research run is active.
    """
    if timeout_seconds <= 0:
        return ""

    timeout_ms = timeout_seconds * 1000
    minutes = max(1, round(timeout_seconds / 60))
    return f"""
        <script>
        (() => {{
            if (window.__idleDisconnectInitialized) return;
            window.__idleDisconnectInitialized = true;

            const IDLE_TIMEOUT_MS = {timeout_ms};
            const ACTIVITY_EVENTS = ["mousemove", "mousedown", "keydown", "scroll", "touchstart", "pointerdown"];
            let idleTimer = null;
            let lastResetAt = 0;
            let disconnectedForIdle = false;
            window.__researchRunActive = false;

            function showIdleOverlay() {{
                const niceguiPopup = document.getElementById("popup");
                if (niceguiPopup) {{
                    niceguiPopup.ariaHidden = true;
                    niceguiPopup.style.display = "none";
                }}
                if (document.getElementById("idle-disconnect-overlay")) return;
                const overlay = document.createElement("div");
                overlay.id = "idle-disconnect-overlay";
                overlay.style.cssText = [
                    "position:fixed",
                    "inset:0",
                    "z-index:99999",
                    "background:rgba(15,23,42,0.78)",
                    "display:flex",
                    "align-items:center",
                    "justify-content:center",
                    "padding:16px",
                    "backdrop-filter:blur(2px)",
                ].join(";");
                overlay.innerHTML = `
                    <div style="max-width:440px;width:100%;background:#ffffff;color:#0f172a;border-radius:12px;padding:24px;box-shadow:0 20px 50px rgba(0,0,0,0.35);font-family:system-ui,sans-serif;text-align:center;">
                        <h3 style="margin:0 0 8px 0;font-size:1.15rem;font-weight:700;">Session Paused Due to Inactivity</h3>
                        <p style="margin:0 0 18px 0;font-size:0.92rem;color:#475569;line-height:1.45;">
                            Disconnected after {minutes} minutes of inactivity so idle cloud instances can shut down cleanly.
                        </p>
                        <button type="button" onclick="window.location.reload()"
                            style="background:#15803d;color:#fff;border:none;border-radius:8px;padding:10px 18px;font-size:0.92rem;font-weight:600;cursor:pointer;">
                            Reconnect Session
                        </button>
                    </div>
                `;
                document.body.appendChild(overlay);
            }}

            function disconnectForIdle() {{
                if (disconnectedForIdle) return;
                if (window.__researchRunActive) {{
                    scheduleTimer();
                    return;
                }}
                disconnectedForIdle = true;
                for (const evt of ACTIVITY_EVENTS) {{
                    window.removeEventListener(evt, onUserActivity, true);
                }}
                try {{
                    if (window.socket) {{
                        if (window.socket.io) {{
                            if (typeof window.socket.io.reconnection === "function") {{
                                window.socket.io.reconnection(false);
                            }}
                            if (window.socket.io.opts) {{
                                window.socket.io.opts.reconnection = false;
                            }}
                        }}
                        window.socket.disconnect();
                    }}
                }} catch (_err) {{
                    // Overlay still informs the user to reload if socket closed earlier.
                }}
                showIdleOverlay();
            }}

            function scheduleTimer() {{
                if (disconnectedForIdle) return;
                if (idleTimer !== null) {{
                    clearTimeout(idleTimer);
                }}
                idleTimer = setTimeout(disconnectForIdle, IDLE_TIMEOUT_MS);
            }}

            function onUserActivity() {{
                const now = Date.now();
                if (now - lastResetAt < 1000) return;
                lastResetAt = now;
                scheduleTimer();
            }}

            window.__setResearchRunActive = (active) => {{
                window.__researchRunActive = Boolean(active);
                if (!window.__researchRunActive) {{
                    lastResetAt = Date.now();
                    scheduleTimer();
                }}
            }};

            for (const evt of ACTIVITY_EVENTS) {{
                window.addEventListener(evt, onUserActivity, {{ capture: true, passive: true }});
            }}
            scheduleTimer();
        }})();
        </script>
    """.strip()


def _status_badge_color(status: str) -> str:
    """Map thesis or pillar status strings to Quasar badge colors."""
    return {
        "INTACT": "positive",
        "AT-RISK": "warning",
        "BROKEN": "negative",
        "UNSPECIFIED": "grey-7",
    }.get(status, "primary")


_CONSOLE_CALLBACK: contextvars.ContextVar[Callable[[str], None] | None] = (
    contextvars.ContextVar("_CONSOLE_CALLBACK", default=None)
)


class _ConsoleLogHandler(logging.Handler):
    """Route Python logging records to the active ContextVar UI console callback."""

    def __init__(self, level: int = logging.INFO) -> None:
        super().__init__(level=level)
        self.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                datefmt="%H:%M:%S",
            )
        )

    def emit(self, record: logging.LogRecord) -> None:
        if record.name.startswith(_IGNORED_LOG_PREFIXES):
            return
        callback = _CONSOLE_CALLBACK.get()
        if callback is None:
            return
        with contextlib.suppress(Exception):
            rendered = self.format(record)
            for line in rendered.splitlines():
                if line.strip():
                    callback(line)


class _ContextTeeTextIO(io.TextIOBase):
    """Thread-safe stream tee routing each thread's lines to its ContextVar callback."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._local = threading.local()
        self._stream_lock = threading.Lock()

    @property
    def encoding(self) -> str:
        return getattr(self._stream, "encoding", "utf-8") or "utf-8"

    def writable(self) -> bool:
        return True

    def isatty(self) -> bool:
        return bool(getattr(self._stream, "isatty", lambda: False)())

    def write(self, s: str) -> int:
        if not s:
            return 0
        with contextlib.suppress(Exception):
            if self._stream is not None:
                with self._stream_lock:
                    self._stream.write(s)

        buf = getattr(self._local, "buffer", "") + s
        callback = _CONSOLE_CALLBACK.get()
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            stripped = line.rstrip("\r")
            if stripped and callback is not None:
                with contextlib.suppress(Exception):
                    callback(stripped)
        self._local.buffer = buf
        return len(s)

    def flush(self) -> None:
        with contextlib.suppress(Exception):
            if self._stream is not None:
                with self._stream_lock:
                    self._stream.flush()

    def flush_remaining(self) -> None:
        """Emit any trailing partial line buffered on the current thread without a newline."""
        self.flush()
        trailing = getattr(self._local, "buffer", "").rstrip("\r")
        self._local.buffer = ""
        callback = _CONSOLE_CALLBACK.get()
        if trailing and callback is not None:
            with contextlib.suppress(Exception):
                callback(trailing)


class _ConsoleCaptureManager:
    """Reference-counted global logger/stdio wrapper supporting concurrent runs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_count = 0
        self._handler: _ConsoleLogHandler | None = None
        self._prior_levels: list[tuple[logging.Logger, int]] = []
        self._orig_stdout: Any = None
        self._orig_stderr: Any = None
        self._stdout_tee: _ContextTeeTextIO | None = None
        self._stderr_tee: _ContextTeeTextIO | None = None

    def acquire(self) -> None:
        """Install shared log handler and stream tees when the first run begins."""
        with self._lock:
            if self._active_count == 0:
                root_logger = logging.getLogger()
                handler = _ConsoleLogHandler(level=logging.INFO)
                root_logger.addHandler(handler)
                self._handler = handler

                prior_levels: list[tuple[logging.Logger, int]] = []
                for logger_name in _CONSOLE_CAPTURE_LOGGERS:
                    target_logger = logging.getLogger(logger_name)
                    prior_levels.append((target_logger, target_logger.level))
                    if target_logger.level == logging.NOTSET or target_logger.level > logging.INFO:
                        target_logger.setLevel(logging.INFO)
                self._prior_levels = prior_levels

                self._orig_stdout = sys.stdout
                self._orig_stderr = sys.stderr
                self._stdout_tee = _ContextTeeTextIO(
                    self._orig_stdout if self._orig_stdout is not None else io.StringIO()
                )
                self._stderr_tee = _ContextTeeTextIO(
                    self._orig_stderr if self._orig_stderr is not None else io.StringIO()
                )
                sys.stdout = self._stdout_tee
                sys.stderr = self._stderr_tee
            self._active_count += 1

    def flush_current_thread(self) -> None:
        """Flush buffered partial stdout/stderr lines from the current thread."""
        if self._stdout_tee is not None:
            self._stdout_tee.flush_remaining()
        if self._stderr_tee is not None:
            self._stderr_tee.flush_remaining()

    def release(self) -> None:
        """Restore global logger/stdio state once the last concurrent run exits."""
        with self._lock:
            if self._active_count <= 0:
                return
            self._active_count -= 1
            if self._active_count == 0:
                sys.stdout = self._orig_stdout
                sys.stderr = self._orig_stderr
                self._stdout_tee = None
                self._stderr_tee = None
                self._orig_stdout = None
                self._orig_stderr = None

                if self._handler is not None:
                    logging.getLogger().removeHandler(self._handler)
                    self._handler = None

                for target_logger, prev_level in self._prior_levels:
                    target_logger.setLevel(prev_level)
                self._prior_levels = []


_CONSOLE_MANAGER = _ConsoleCaptureManager()


@contextlib.contextmanager
def capture_console_output(on_line: Callable[[str], None]) -> Iterator[None]:
    """Capture logging records and stdout/stderr lines isolated per run via ContextVar."""
    _CONSOLE_MANAGER.acquire()
    token = _CONSOLE_CALLBACK.set(on_line)
    try:
        yield
    finally:
        try:
            _CONSOLE_MANAGER.flush_current_thread()
        finally:
            _CONSOLE_CALLBACK.reset(token)
            _CONSOLE_MANAGER.release()


def _run_research_with_console(
    on_line: Callable[[str], None],
    ticker: str,
    **kwargs: Any,
) -> ResearchState:
    """Execute ``run_research`` while forwarding console output to ``on_line``."""
    with capture_console_output(on_line):
        return run_research(ticker, **kwargs)


class ActiveRunController:
    """Coordinate active research run state and cooperative abort signalling."""

    def __init__(self) -> None:
        self.active: bool = False
        self.cancel_event: threading.Event | None = None

    def start(self) -> threading.Event:
        """Mark a run active and return a fresh cancellation ``threading.Event``."""
        event = threading.Event()
        self.cancel_event = event
        self.active = True
        return event

    def request_abort(self) -> bool:
        """Signal the active run to abort; return True only when newly signalled."""
        if not self.active or self.cancel_event is None or self.cancel_event.is_set():
            return False
        self.cancel_event.set()
        return True

    def finish(self) -> None:
        """Clear active run state once execution completes, fails, or aborts."""
        self.active = False
        self.cancel_event = None


def format_filings_evaluated_label(memo: InvestmentMemo) -> str:
    """Format a concise provenance banner for evaluated filings at the top of the memo."""
    if memo.source_filings:
        entries: list[str] = []
        for rec in memo.source_filings:
            details = [
                f"Period: {rec.period_of_report or 'Unknown'}",
                f"Filed: {rec.filing_date or 'Unknown'}",
                f"Accession: {rec.accession_number or 'Unknown'}",
            ]
            entries.append(f"{rec.form} ({' | '.join(details)})")
        return "Filings Evaluated — Source: sec_edgar | " + "; ".join(entries)
    if has_local_fixture(memo.ticker):
        return f"Filings Evaluated — Source: local_fixture ({memo.ticker})"
    return "Filings Evaluated — None recorded"


def extract_filing_warnings(state: ResearchState) -> list[str]:
    """Return human-readable filing/period alignment warnings from ``state['audit_trail']``."""
    return [
        str(entry).removeprefix("[WARNING]").strip()
        for entry in (state.get("audit_trail") or [])
        if str(entry).startswith("[WARNING]")
    ]


def _render_warnings_banner(warnings: Sequence[str] | None) -> None:
    """Render an amber warning card when a recent 8-K precedes its 10-Q/10-K or periods differ."""
    if not warnings:
        return
    with ui.card().classes("w-full bg-amber-1 text-dark border border-warning"):
        with ui.row().classes("items-center gap-2"):
            ui.icon("warning", color="warning")
            ui.label("Pending 10-Q / 10-K & Filing Alignment Notice").classes(
                "text-subtitle2 font-bold"
            )
        ui.markdown("\n".join(f"- {warning}" for warning in warnings)).classes("text-sm")


def _render_memo_tab(
    container: ui.column,
    memo: InvestmentMemo | None,
    *,
    filing_warnings: Sequence[str] | None = None,
    halted_reason: str | None = None,
) -> None:
    """Render the Memo & Takeaways tab contents."""
    container.clear()
    with container:
        _render_warnings_banner(filing_warnings)
        if memo is None:
            with ui.card().classes("w-full"):
                if halted_reason:
                    ui.label(
                        "Run terminated early — try again once the 10-Q or 10-K has been filed."
                    ).classes("text-subtitle1 font-medium text-warning")
                    ui.label(
                        "No LLM calls were made so tokens and processing were conserved."
                    ).classes("text-sm text-grey-7")
                else:
                    ui.label("No investment memo generated.").classes("text-subtitle1 text-grey")
            return

        with ui.card().classes("w-full"):
            with ui.row().classes("w-full items-center justify-between"):
                ui.label(f"{memo.ticker} — Executive Summary").classes("text-h6 font-bold")
                with ui.row().classes("items-center gap-2"):
                    ui.label("Current Overall Thesis Status:").classes(
                        "text-sm font-medium opacity-80"
                    )
                    ui.badge(
                        memo.overall_thesis_status,
                        color=_status_badge_color(memo.overall_thesis_status),
                    ).classes("text-sm px-3 py-1")
            ui.label(format_filings_evaluated_label(memo)).classes(
                "text-xs text-grey-7 mt-1"
            )
            if memo.transcript_metadata is not None:
                tm = memo.transcript_metadata
                parts = [f"Source: {tm.source}"]
                if tm.quarter:
                    parts.append(f"Quarter: {tm.quarter}")
                if tm.transcript_date:
                    parts.append(f"Date: {tm.transcript_date}")
                ui.label("Transcript Evaluated — " + " | ".join(parts)).classes(
                    "text-xs text-grey-7 mt-1"
                )
            ui.markdown(memo.executive_summary).classes("mt-2")

        with ui.card().classes("w-full"):
            ui.label("Key Financial Takeaways").classes("text-subtitle1 font-bold")
            if memo.key_financial_takeaways:
                bullets = "\n".join(f"- {item}" for item in memo.key_financial_takeaways)
                ui.markdown(bullets)
            else:
                ui.label("None recorded.").classes("text-grey")

        with ui.card().classes("w-full"):
            ui.label("Thesis Pillar Verdicts").classes("text-subtitle1 font-bold")
            if not memo.pillar_verdicts:
                ui.label(
                    "Quarterly Takeaway Mode (no thesis pillars evaluated)."
                ).classes("text-italic text-grey")
            else:
                for verdict in memo.pillar_verdicts:
                    with ui.card().props("flat bordered").classes("w-full my-1"):
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label(verdict.pillar_name).classes("font-semibold")
                            ui.badge(
                                verdict.status,
                                color=_status_badge_color(verdict.status),
                            )
                        ui.label(f"Assumption: {verdict.original_assumption}").classes(
                            "text-sm text-grey-7"
                        )
                        if verdict.supporting_evidence:
                            ui.markdown(
                                "**Supporting:**\n\n"
                                + "\n".join(f"- {e}" for e in verdict.supporting_evidence)
                            )
                        if verdict.disconfirming_evidence:
                            ui.markdown(
                                "**Disconfirming:**\n\n"
                                + "\n".join(f"- {e}" for e in verdict.disconfirming_evidence)
                            )
                        if verdict.citations:
                            ui.label(
                                "Citations: " + "; ".join(verdict.citations)
                            ).classes("text-xs text-grey")

        with ui.card().classes("w-full"):
            ui.label("Recommended Follow-Up Questions").classes("text-subtitle1 font-bold")
            if memo.recommended_follow_up_questions:
                ui.markdown(
                    "\n".join(f"- {q}" for q in memo.recommended_follow_up_questions)
                )
            else:
                ui.label("None recorded.").classes("text-grey")


def _render_financials_tab(
    container: ui.column,
    financials: NormalizedFinancials | None,
    *,
    filing_warnings: Sequence[str] | None = None,
    halted_reason: str | None = None,
) -> None:
    """Render the House Financials tab contents."""
    container.clear()
    with container:
        _render_warnings_banner(filing_warnings)
        if financials is None:
            with ui.card().classes("w-full"):
                msg = (
                    "Financial analysis skipped — awaiting the corresponding Form 10-Q or Form 10-K filing."
                    if halted_reason
                    else "No normalized financials available."
                )
                ui.label(msg).classes("text-subtitle1 text-grey")
            return

        cf_basis = str(financials.extra_metrics.get("cash_flow_period_basis", "3M / Standard"))
        with ui.row().classes("w-full gap-3 flex-wrap"):
            for title, val in (
                ("GAAP Operating Income", f"${financials.gaap_operating_income:,.1f}M"),
                ("House Adjusted EBIT", f"${financials.house_adjusted_ebit:,.1f}M"),
                ("House Free Cash Flow", f"${financials.house_free_cash_flow:,.1f}M"),
                ("Cash Flow Period Basis", cf_basis),
            ):
                with ui.card().classes("min-w-[180px] flex-1"):
                    ui.label(title).classes("text-xs text-grey uppercase")
                    ui.label(val).classes("text-h6 font-bold")

        with ui.card().classes("w-full"):
            ui.label(
                f"Non-GAAP Adjustments ({financials.ticker} — {financials.period})"
            ).classes("text-subtitle1 font-bold")
            if financials.adjustments:
                columns = [
                    {"name": "item_name", "label": "Line Item", "field": "item_name", "align": "left"},
                    {"name": "amount_millions", "label": "Impact ($M)", "field": "amount_millions"},
                    {"name": "treatment", "label": "House Treatment", "field": "treatment", "align": "left"},
                    {"name": "filing_citation", "label": "Citation", "field": "filing_citation", "align": "left"},
                ]
                rows = [item.model_dump() for item in financials.adjustments]
                ui.table(columns=columns, rows=rows).classes("w-full")
            else:
                ui.label("No adjustments recorded.").classes("text-grey")

        with ui.card().classes("w-full"):
            ui.label("Accounting Red Flags & Derived Metrics").classes("text-subtitle1 font-bold")
            if financials.accounting_red_flags:
                ui.markdown(
                    "\n".join(f"- {flag}" for flag in financials.accounting_red_flags)
                )
            else:
                ui.label("No accounting red flags flagged.").classes("text-grey")

            if financials.extra_metrics:
                metrics_md = "\n".join(
                    f"- `{k}`: `{v}`" for k, v in sorted(financials.extra_metrics.items())
                )
                with ui.expansion("Derived & Extra Metrics", icon="analytics").classes("w-full mt-2"):
                    ui.markdown(metrics_md)


def _render_filings_table(records: Sequence[Any]) -> None:
    """Render a provenance table for evaluated or prior comparison SEC filings."""
    columns = [
        {"name": "form", "label": "Form", "field": "form", "align": "left"},
        {"name": "filing_date", "label": "Filing Date", "field": "filing_date", "align": "left"},
        {"name": "period_of_report", "label": "Report Period", "field": "period_of_report", "align": "left"},
        {"name": "accession_number", "label": "Accession Number", "field": "accession_number", "align": "left"},
        {"name": "description", "label": "Description", "field": "description", "align": "left"},
    ]
    rows = [
        {
            "form": rec.form,
            "filing_date": rec.filing_date,
            "period_of_report": rec.period_of_report or "N/A",
            "accession_number": rec.accession_number,
            "description": rec.description or "",
        }
        for rec in records
    ]
    ui.table(columns=columns, rows=rows).classes("w-full")


def _render_audit_tab(
    container: ui.column,
    state: ResearchState,
    serialized_json: str,
    ticker: str,
) -> None:
    """Render the Audit & Filings tab contents."""
    container.clear()
    errors = state.get("errors") or []
    source_filings = state.get("source_filings") or []
    final_memo = state.get("final_memo")
    compared_records = list(
        state.get("compared_filings")
        or (final_memo.compared_filings if final_memo is not None else [])
        or []
    )
    audit_trail = state.get("audit_trail") or []
    filing_warnings = extract_filing_warnings(state)
    halted_reason = state.get("halted_reason")

    with container:
        if errors:
            with ui.card().classes("w-full bg-red-1 border border-red-4"):
                ui.label("Pipeline Errors").classes("text-subtitle1 font-bold text-negative")
                ui.markdown("\n".join(f"- {err}" for err in errors))
        elif halted_reason:
            with ui.card().classes("w-full border border-warning"):
                ui.label(
                    "Run halted early before LLM processing (awaiting Form 10-Q / 10-K filing)."
                ).classes("text-warning font-medium")
        else:
            with ui.card().classes("w-full border border-positive"):
                ui.label("Pipeline completed with zero errors.").classes("text-positive font-medium")

        _render_warnings_banner(filing_warnings)

        with ui.card().classes("w-full"):
            ui.label("SEC Source Filings Provenance").classes("text-subtitle1 font-bold")
            if source_filings:
                _render_filings_table(source_filings)
            else:
                ui.label("Local fixture run (no live SEC EDGAR filings fetched).").classes(
                    "text-grey"
                )

        with ui.card().classes("w-full"):
            ui.label("SEC Filing Redline Diff Analysis").classes("text-subtitle1 font-bold")
            diff_analysis = state.get("filing_diff_analysis")
            if diff_analysis is not None:
                compared = ", ".join(diff_analysis.compared_filings) or "N/A"
                ui.markdown(
                    f"- **Current Filing:** `{diff_analysis.current_filing}`\n"
                    f"- **Compared Filings:** `{compared}`\n"
                    f"- **Overall Diff Risk:** `{diff_analysis.overall_diff_risk}` "
                    f"({len(diff_analysis.signals)} signal(s))\n"
                    f"- **Summary:** {diff_analysis.summary}"
                )
            else:
                ui.label("No SEC filing redline diffs evaluated.").classes("text-grey")
            if compared_records:
                ui.label("Prior Filings Compared (Audit Provenance)").classes(
                    "text-subtitle2 font-bold mt-2"
                )
                _render_filings_table(compared_records)

        with ui.card().classes("w-full"):
            ui.label("Earnings Transcript Provenance").classes("text-subtitle1 font-bold")
            transcript_meta = state.get("transcript_metadata")
            if transcript_meta is not None:
                ui.markdown(
                    f"- **Source:** `{transcript_meta.source}`\n"
                    f"- **Quarter:** `{transcript_meta.quarter or 'N/A'}`\n"
                    f"- **Call Date:** `{transcript_meta.transcript_date or 'N/A'}`\n"
                    f"- **Reference:** `{transcript_meta.reference or 'N/A'}`"
                )
            else:
                ui.label("No earnings transcript evaluated.").classes("text-grey")

        with ui.card().classes("w-full"):
            with ui.row().classes("w-full items-center justify-between"):
                ui.label("Execution Audit Trail").classes("text-subtitle1 font-bold")
                ui.button(
                    "Export JSON",
                    icon="download",
                    on_click=lambda: ui.download(
                        serialized_json.encode("utf-8"),
                        filename=f"{ticker.lower()}_research_output.json",
                        media_type="application/json",
                    ),
                ).props("outline size=sm")
            if audit_trail:
                ui.markdown("\n".join(f"- {entry}" for entry in audit_trail))
            else:
                ui.label("No audit entries recorded.").classes("text-grey")

        with ui.expansion("Raw JSON Output", icon="code").classes("w-full"):
            ui.code(serialized_json, language="json").classes("w-full")


@ui.page("/")
def research_page(client: Client) -> None:
    """Render the main NiceGUI research dashboard."""
    load_dotenv(".env", override=False)
    active_model = (os.getenv("DEFAULT_MODEL") or "").strip() or DEFAULT_MODEL_NAME
    synth_model = (os.getenv("LLM_SYNTHESIS_MODEL") or "").strip()
    dark_mode = ui.dark_mode()

    session_upload: dict[str, str | None] = {"filename": None, "text": None}
    run_controller = ActiveRunController()

    ui.add_head_html(
        """
        <style>
        .compact-uploader { max-width: 100%; }
        .compact-uploader .q-uploader__header { min-height: 34px; }
        .compact-uploader .q-uploader__list {
            min-height: 22px !important;
            max-height: 48px !important;
            padding: 4px !important;
        }
        .single-line-btn .q-btn__content {
            flex-wrap: nowrap !important;
            white-space: nowrap !important;
        }
        </style>
        """
    )
    idle_disconnect_script = build_idle_disconnect_script(
        resolve_idle_disconnect_seconds()
    )
    if idle_disconnect_script:
        ui.add_body_html(idle_disconnect_script)

    with ui.header().classes("items-center justify-between px-4"):
        with ui.row().classes("items-center gap-3"):
            drawer_btn = ui.button(icon="menu").props("flat round dense color=white")
            with ui.column().classes("gap-0"):
                ui.label("Quarterly Investment Research Memo Generation Agent").classes(
                    "text-lg font-bold leading-tight"
                )
                with ui.row().classes("items-center gap-1 text-xs text-blue-1 opacity-80"):
                    ui.label("Built by Russell Bisker ·")
                    ui.link(
                        "GitHub",
                        "https://github.com/rbisker/investment-research-agent",
                        new_tab=True,
                    ).classes("text-blue-1 underline hover:text-white")
        with ui.row().classes("items-center gap-3"):
            with ui.column().classes("items-end gap-1"):
                ui.badge(f"Default LLM: {active_model}", color="secondary").classes(
                    "text-xs px-2 py-0.5"
                )
                if synth_model and synth_model != active_model:
                    ui.badge(f"Memo Synthesis LLM: {synth_model}", color="accent").classes(
                        "text-xs px-2 py-0.5"
                    )
            ui.switch("Dark Mode").bind_value(dark_mode).props(
                'color="amber" keep-color checked-icon="dark_mode" unchecked-icon="light_mode"'
            )

    with ui.left_drawer(value=True).classes("p-3 gap-2") as left_drawer:
        drawer_btn.on_click(left_drawer.toggle)
        ui.label("Research Controls").classes("text-subtitle1 font-bold")

        source_mode = ui.radio(
            [SAMPLE_MODE_LABEL, LIVE_MODE_LABEL],
            value=SAMPLE_MODE_LABEL,
        ).props("dense").classes("w-full")

        sample_select = ui.select(
            options=SAMPLE_COMPANIES,
            value="ACME",
            label="Sample Company",
        ).props("dense").classes("w-full")
        live_input = ui.input(
            label="Live SEC EDGAR Ticker",
            value="",
            placeholder="Enter US Ticker Here",
        ).props("dense stack-label").classes("w-full")

        with ui.column().classes("w-full gap-2") as live_options_container:
            thesis_editor_state: dict[str, bool] = {"auto_pop_pending": True}

            with ui.row().classes("w-full items-center justify-between"):
                ui.label("Optional Investment Thesis").classes("text-sm font-bold")
                expand_thesis_btn = (
                    ui.button(icon="open_in_full")
                    .props("flat dense round size=xs")
                    .tooltip("Pop out larger thesis editor")
                )

            thesis_input = ui.textarea(
                placeholder="Optional: leave blank on Live EDGAR for Quarterly Takeaway Mode.",
            ).props("rows=2 dense outlined").classes("w-full")

            with ui.dialog() as thesis_dialog, ui.card().classes("w-[720px] max-w-[92vw] p-4 gap-3"):
                with ui.row().classes("w-full items-center justify-between"):
                    ui.label("Optional Investment Thesis").classes("text-subtitle1 font-bold")
                    ui.button(icon="close", on_click=thesis_dialog.close).props(
                        "flat round dense size=sm"
                    )
                ui.label(
                    "Enter your falsifiable thesis pillars and break triggers "
                    "(leave blank for Quarterly Takeaway Mode)."
                ).classes("text-xs text-grey-7")
                dialog_thesis_input = (
                    ui.textarea(
                        placeholder="e.g., Pillar 1: NDR >= 115% (breaks if < 110%)...",
                    )
                    .props("rows=14 outlined autofocus")
                    .classes("w-full")
                )
                dialog_thesis_input.bind_value(thesis_input, "value")
                with ui.row().classes("w-full items-center justify-end gap-2"):
                    ui.button(
                        "Clear",
                        icon="clear",
                        on_click=lambda: (
                            thesis_input.set_value(""),
                            thesis_editor_state.update({"auto_pop_pending": True}),
                        ),
                    ).props("outline dense no-caps size=sm")
                    ui.button("Done", icon="check", on_click=thesis_dialog.close).props(
                        "dense no-caps color=primary"
                    )

            def _open_thesis_dialog() -> None:
                if not thesis_dialog.value:
                    thesis_dialog.open()
                    dialog_thesis_input.run_method("focus")

            def _on_thesis_typed(e: Any) -> None:
                val = str(getattr(e, "value", "") or "")
                if (
                    val.strip()
                    and not thesis_dialog.value
                    and thesis_editor_state["auto_pop_pending"]
                ):
                    thesis_editor_state["auto_pop_pending"] = False
                    _open_thesis_dialog()
                elif not val.strip() and not thesis_dialog.value:
                    thesis_editor_state["auto_pop_pending"] = True

            expand_thesis_btn.on_click(_open_thesis_dialog)
            thesis_input.on_value_change(_on_thesis_typed)

            ui.separator().classes("my-1")
            ui.label("Optional Transcript (.md / .txt)").classes("text-sm font-bold")

            default_upload_status = (
                "If no transcript is uploaded, the app will attempt automatic retrieval via Alpha Vantage."
            )
            upload_status_label = ui.label(default_upload_status).classes("text-xs text-grey-7")

            async def _handle_upload(e: UploadEventArguments) -> None:
                try:
                    raw_bytes = await e.file.read()
                    filename, decoded_text = decode_transcript_upload(e.file.name, raw_bytes)
                    session_upload["filename"] = filename
                    session_upload["text"] = decoded_text
                    upload_status_label.set_text(
                        f"Loaded: {filename} ({len(decoded_text):,} chars)"
                    )
                    ui.notify(f"Loaded transcript '{filename}'", type="positive")
                except ValueError as exc:
                    session_upload["filename"] = None
                    session_upload["text"] = None
                    upload_status_label.set_text(f"Upload rejected: {exc}")
                    ui.notify(str(exc), type="negative")

            upload_widget = (
                ui.upload(
                    label="Upload .md or .txt",
                    auto_upload=True,
                    max_files=1,
                    on_upload=_handle_upload,
                )
                .props('accept=".md,.txt" flat bordered hide-upload-btn')
                .classes("w-full compact-uploader text-xs")
            )

            def _clear_upload() -> None:
                session_upload["filename"] = None
                session_upload["text"] = None
                upload_widget.reset()
                upload_status_label.set_text(default_upload_status)

            ui.button("Clear Transcript", icon="clear", on_click=_clear_upload).props(
                "outline dense size=sm"
            ).classes("w-full")

        def _sync_source_inputs() -> None:
            is_sample = is_sample_mode(str(source_mode.value))
            sample_select.set_visibility(is_sample)
            live_input.set_visibility(not is_sample)
            live_options_container.set_visibility(not is_sample)

        source_mode.on_value_change(lambda _e: _sync_source_inputs())
        _sync_source_inputs()

        ui.separator().classes("my-1")

        with ui.row().classes("w-full items-center gap-2 no-wrap"):
            run_button = (
                ui.button("Analyze Most Recent Quarter", icon="play_arrow")
                .props("no-caps dense color=green-8")
                .classes("flex-1 single-line-btn text-xs px-2")
            )
            spinner = ui.spinner("dots", size="sm")
            spinner.set_visibility(False)

        abort_button = (
            ui.button("Abort Active Run", icon="stop")
            .props("no-caps dense color=red-8")
            .classes("w-1/2 single-line-btn text-xs px-2 self-center")
        )
        abort_button.disable()
        abort_button.set_visibility(False)

        progress_bar = ui.linear_progress(value=0.0, show_value=False).classes("w-full")
        status_label = ui.label("Ready").classes("text-xs text-grey")

    with ui.column().classes("w-full p-4"):
        with ui.tabs().classes("w-full") as tabs:
            memo_tab = ui.tab("Memo & Takeaways", icon="summarize")
            financials_tab = ui.tab("House Financials", icon="account_balance")
            audit_tab = ui.tab("Audit & Filings", icon="fact_check")
            console_tab = ui.tab("Console", icon="terminal")

        with ui.tab_panels(tabs, value=memo_tab).classes("w-full"):
            with ui.tab_panel(memo_tab):
                memo_container = ui.column().classes("w-full gap-3")
                _render_memo_tab(memo_container, None)
            with ui.tab_panel(financials_tab):
                financials_container = ui.column().classes("w-full gap-3")
                _render_financials_tab(financials_container, None)
            with ui.tab_panel(audit_tab):
                audit_container = ui.column().classes("w-full gap-3")
                with audit_container:
                    ui.label("Run research to inspect SEC provenance and audit logs.").classes(
                        "text-grey"
                    )
            with ui.tab_panel(console_tab), ui.card().classes("w-full"):
                with ui.row().classes("w-full items-center justify-between"):
                    ui.label("Live Console Output").classes("text-subtitle1 font-bold")
                    ui.button(
                        "Clear Console",
                        icon="delete_sweep",
                        on_click=lambda: console_log.clear(),
                    ).props("outline size=sm")
                ui.label(
                    "Streams pipeline milestones, application logs, and stdout/stderr "
                    f"(retained up to {CONSOLE_LOG_MAX_LINES} lines)."
                ).classes("text-xs text-grey")
                console_log = ui.log(max_lines=CONSOLE_LOG_MAX_LINES).classes(
                    "w-full h-96 font-mono text-xs bg-grey-10 text-grey-2 rounded p-2"
                )

    def _on_abort_clicked() -> None:
        if not run_controller.request_abort():
            return
        abort_button.disable()
        if not client.is_deleted and client.id in Client.instances:
            status_label.set_text("Aborting active run...")
            console_log.push(
                "[ABORT] Abort requested by user — halting at next checkpoint..."
            )
            ui.notify("Aborting active run...", type="warning")

    async def _on_run_clicked() -> None:
        if run_controller.active:
            return
        try:
            ticker = resolve_target_ticker(
                str(source_mode.value),
                str(sample_select.value) if sample_select.value else None,
                str(live_input.value) if live_input.value else None,
            )
        except ValueError as exc:
            ui.notify(str(exc), type="warning")
            return

        if not is_sample_mode(str(source_mode.value)):
            live_input.set_value(ticker)

        cancel_event = run_controller.start()
        ui.run_javascript("window.__setResearchRunActive?.(true);")
        run_button.disable()
        abort_button.enable()
        abort_button.set_visibility(True)
        spinner.set_visibility(True)
        progress_bar.set_value(0.02)
        status_label.set_text(f"Initializing research for {ticker}...")
        console_log.push(f"=== Starting research run for {ticker} ===")

        loop = asyncio.get_running_loop()

        def _push_console_line(line: str) -> None:
            if client.is_deleted or client.id not in Client.instances:
                return
            console_log.push(line)

        def _on_console_line(line: str) -> None:
            if client.is_deleted or client.id not in Client.instances:
                return
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(_push_console_line, line)
            except RuntimeError:
                pass

        def _apply_progress(pct: int, msg: str) -> None:
            if cancel_event.is_set() or client.is_deleted or client.id not in Client.instances:
                return
            progress_bar.set_value(max(0.0, min(1.0, pct / 100.0)))
            status_label.set_text(f"[{pct}%] {msg}")
            console_log.push(f"[{pct}%] {msg}")

        def _on_progress(pct: int, msg: str) -> None:
            if cancel_event.is_set() or client.is_deleted or client.id not in Client.instances:
                return
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(_apply_progress, pct, msg)
            except RuntimeError:
                pass

        run_kwargs = build_run_research_kwargs(
            str(source_mode.value),
            thesis_input.value,
            session_upload["text"],
        )

        extra_transcript_kwargs: dict[str, Any] = {}
        if not is_sample_mode(str(source_mode.value)) and session_upload["text"] is not None:
            extra_transcript_kwargs["transcript_source"] = "uploaded"
            extra_transcript_kwargs["transcript_reference"] = session_upload["filename"]

        try:
            result_state = await run.io_bound(
                _run_research_with_console,
                _on_console_line,
                ticker,
                thesis_text=run_kwargs["thesis_text"],
                transcript_text=run_kwargs["transcript_text"],
                transcript_provider=run_kwargs["transcript_provider"],
                on_progress=_on_progress,
                cancel_event=cancel_event,
                **extra_transcript_kwargs,
            )
            if cancel_event.is_set():
                raise ResearchCancelledError(f"Research run aborted for {ticker}.")
            if not client.is_deleted and client.id in Client.instances:
                serialized_json = serialize_research_state(result_state)
                filing_warnings = extract_filing_warnings(result_state)
                halted_reason = result_state.get("halted_reason")
                _render_memo_tab(
                    memo_container,
                    result_state.get("final_memo"),
                    filing_warnings=filing_warnings,
                    halted_reason=halted_reason,
                )
                _render_financials_tab(
                    financials_container,
                    result_state.get("financials"),
                    filing_warnings=filing_warnings,
                    halted_reason=halted_reason,
                )
                _render_audit_tab(audit_container, result_state, serialized_json, ticker)
                progress_bar.set_value(1.0)
                run_errors = result_state.get("errors") or []
                for err in run_errors:
                    console_log.push(f"[ERROR] {err}")
                if run_errors:
                    summary = f"[100%] Completed research for {ticker} with {len(run_errors)} error(s)"
                    status_label.set_text(summary)
                    console_log.push(summary)
                    ui.notify(
                        f"Research completed for {ticker} with {len(run_errors)} error(s)",
                        type="warning",
                    )
                elif halted_reason:
                    summary = (
                        f"[Halted] {ticker}: corresponding 10-Q/10-K not filed yet — "
                        "try again once filed"
                    )
                    status_label.set_text(summary)
                    console_log.push(f"[WARNING] {halted_reason}")
                    console_log.push(summary)
                    ui.notify(
                        halted_reason,
                        type="warning",
                        timeout=12000,
                    )
                elif filing_warnings:
                    summary = (
                        f"[100%] Completed research for {ticker} "
                        f"(notice: see filing alignment warnings)"
                    )
                    status_label.set_text(summary)
                    console_log.push(summary)
                    ui.notify(
                        filing_warnings[0],
                        type="warning",
                        timeout=10000,
                    )
                else:
                    status_label.set_text(f"[100%] Completed research for {ticker}")
                    console_log.push(f"[100%] Completed research for {ticker}")
                    ui.notify(f"Research complete for {ticker}", type="positive")
            del result_state
        except ResearchCancelledError:
            if not client.is_deleted and client.id in Client.instances:
                progress_bar.set_value(0.0)
                status_label.set_text(f"Aborted research run for {ticker}")
                console_log.push(f"[ABORT] Research run aborted for {ticker}.")
                ui.notify(f"Aborted research run for {ticker}", type="warning")
        except Exception as exc:  # noqa: BLE001
            if not client.is_deleted and client.id in Client.instances:
                status_label.set_text(f"Failed: {exc}")
                console_log.push(f"[ERROR] Research run failed: {exc}")
                ui.notify(f"Research run failed: {exc}", type="negative")
        finally:
            run_controller.finish()
            if not client.is_deleted and client.id in Client.instances:
                ui.run_javascript("window.__setResearchRunActive?.(false);")
                spinner.set_visibility(False)
                abort_button.disable()
                abort_button.set_visibility(False)
                run_button.enable()
            gc.collect()

    run_button.on_click(_on_run_clicked)
    abort_button.on_click(_on_abort_clicked)


def main() -> None:
    """Start the NiceGUI web interface."""
    reload_enabled = resolve_reload_enabled()
    ui.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8080")),
        title="Quarterly Investment Research Memo Generation Agent",
        reconnect_timeout=resolve_reconnect_timeout_seconds(),
        reload=reload_enabled,
        uvicorn_reload_dirs=str(Path(__file__).resolve().parent),
        uvicorn_reload_includes="*.py",
        show=False,
    )


if __name__ in {"__main__", "__mp_main__"}:
    main()
