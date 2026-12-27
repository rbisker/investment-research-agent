"""Unit tests for the NiceGUI web app helpers and Render deployment blueprint."""

from __future__ import annotations

import json
import logging
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import BaseModel

from research_agent.graph import ResearchCancelledError
from research_agent.schemas import (
    FilingAuditRecord,
    FilingDiffAnalysis,
    InvestmentMemo,
    NormalizedFinancials,
    ResearchState,
    TranscriptAnalysis,
    TranscriptAuditRecord,
)
from research_agent.web_app import (
    LIVE_MODE_LABEL,
    SAMPLE_COMPANIES,
    SAMPLE_MODE_LABEL,
    ActiveRunController,
    _run_research_with_console,
    build_idle_disconnect_script,
    build_run_research_kwargs,
    capture_console_output,
    decode_transcript_upload,
    extract_filing_warnings,
    format_filings_evaluated_label,
    is_sample_mode,
    resolve_idle_disconnect_seconds,
    resolve_reconnect_timeout_seconds,
    resolve_reload_enabled,
    resolve_target_ticker,
    serialize_research_state,
)


def test_decode_transcript_upload_accepts_md_and_txt_utf8() -> None:
    name_md, text_md = decode_transcript_upload(
        "C:\\fakepath\\PANW_Q1.MD",
        "\ufeff# PANW Earnings Call\nRevenue grew 14%.".encode(),
    )
    assert name_md == "PANW_Q1.MD"
    assert text_md == "# PANW Earnings Call\nRevenue grew 14%."

    name_txt, text_txt = decode_transcript_upload(
        "transcript.txt",
        b"  Operator: Welcome to the call.  \n",
    )
    assert name_txt == "transcript.txt"
    assert text_txt == "Operator: Welcome to the call."


def test_decode_transcript_upload_rejects_invalid_extensions_empty_and_bad_utf8() -> None:
    with pytest.raises(ValueError, match="Only .md, .txt files are accepted"):
        decode_transcript_upload("deck.pdf", b"%PDF-1.4")

    with pytest.raises(ValueError, match="Only .md, .txt files are accepted"):
        decode_transcript_upload("notes.docx", b"binary")

    with pytest.raises(ValueError, match="Only .md, .txt files are accepted"):
        decode_transcript_upload("README", b"no extension")

    with pytest.raises(ValueError, match="valid UTF-8"):
        decode_transcript_upload("corrupt.txt", b"\xff\xfe\x80\x81")

    with pytest.raises(ValueError, match="empty"):
        decode_transcript_upload("blank.md", b"   \n\t  ")


def test_resolve_target_ticker_normalizes_sample_and_live_inputs() -> None:
    assert is_sample_mode(SAMPLE_MODE_LABEL) is True
    assert is_sample_mode(LIVE_MODE_LABEL) is False
    assert set(SAMPLE_COMPANIES.keys()) == {"ACME", "WIDG"}

    assert resolve_target_ticker(SAMPLE_MODE_LABEL, "acme", "PANW") == "ACME"
    assert resolve_target_ticker(SAMPLE_MODE_LABEL, " WIDG ", "") == "WIDG"

    with pytest.raises(ValueError, match="Unknown sample company"):
        resolve_target_ticker(SAMPLE_MODE_LABEL, "MSFT", "PANW")

    assert resolve_target_ticker(LIVE_MODE_LABEL, "ACME", "  panw  ") == "PANW"
    assert resolve_target_ticker(LIVE_MODE_LABEL, "ACME", "brk.b") == "BRK.B"

    with pytest.raises(ValueError, match="enter a ticker symbol"):
        resolve_target_ticker(LIVE_MODE_LABEL, "ACME", "   ")

    with pytest.raises(ValueError, match="Invalid ticker symbol"):
        resolve_target_ticker(LIVE_MODE_LABEL, "ACME", "PANW/BAD!")


def test_build_run_research_kwargs_ignores_stale_live_inputs_in_sample_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRANSCRIPT_PROVIDER", raising=False)

    assert build_run_research_kwargs(
        SAMPLE_MODE_LABEL,
        thesis_value="Stale live thesis text",
        uploaded_transcript="Stale PANW transcript",
    ) == {"thesis_text": None, "transcript_text": None, "transcript_provider": None}

    assert build_run_research_kwargs(
        LIVE_MODE_LABEL,
        thesis_value="  Long PANW thesis  ",
        uploaded_transcript="PANW Q1 transcript",
    ) == {
        "thesis_text": "Long PANW thesis",
        "transcript_text": "PANW Q1 transcript",
        "transcript_provider": "alpha_vantage",
    }

    assert build_run_research_kwargs(
        LIVE_MODE_LABEL,
        thesis_value="   ",
        uploaded_transcript=None,
    ) == {
        "thesis_text": None,
        "transcript_text": None,
        "transcript_provider": "alpha_vantage",
    }

    monkeypatch.setenv("TRANSCRIPT_PROVIDER", "local")
    assert build_run_research_kwargs(
        LIVE_MODE_LABEL,
        thesis_value=None,
        uploaded_transcript=None,
    )["transcript_provider"] == "local"


def test_serialize_research_state_handles_pydantic_models() -> None:
    state: ResearchState = {
        "ticker": "PANW",
        "thesis_text": "",
        "financials": NormalizedFinancials(
            ticker="PANW",
            period="Q1 2027",
            gaap_operating_income=300.0,
            house_adjusted_ebit=300.0,
            house_free_cash_flow=450.0,
            adjustments=[],
            accounting_red_flags=[],
            extra_metrics={"cash_flow_period_basis": "3M"},
        ),
        "transcript_analysis": None,
        "final_memo": InvestmentMemo(
            ticker="PANW",
            executive_summary="Clean Q1 summary.",
            overall_thesis_status="UNSPECIFIED",
            pillar_verdicts=[],
            key_financial_takeaways=["Takeaway 1"],
            recommended_follow_up_questions=["Question 1"],
            source_filings=[
                FilingAuditRecord(
                    form="10-Q",
                    filing_date="2026-11-20",
                    period_of_report="2026-10-31",
                    accession_number="0001327567-26-000045",
                    description="Primary quarterly report",
                )
            ],
            transcript_metadata=TranscriptAuditRecord(
                source="alpha_vantage",
                quarter="2026Q4",
                transcript_date="2026-11-18",
                reference="alpha_vantage:PANW",
            ),
        ),
        "source_filings": [],
        "transcript_metadata": TranscriptAuditRecord(
            source="alpha_vantage",
            quarter="2026Q4",
            transcript_date="2026-11-18",
            reference="alpha_vantage:PANW",
        ),
        "audit_trail": ["Ingested SEC 10-Q"],
        "errors": [],
    }
    payload = json.loads(serialize_research_state(state))
    assert payload["ticker"] == "PANW"
    assert payload["final_memo"]["overall_thesis_status"] == "UNSPECIFIED"
    assert payload["final_memo"]["source_filings"][0]["accession_number"] == "0001327567-26-000045"
    assert payload["final_memo"]["transcript_metadata"]["quarter"] == "2026Q4"
    assert payload["final_memo"]["transcript_metadata"]["transcript_date"] == "2026-11-18"


def test_render_yaml_matches_free_tier_blueprint() -> None:
    render_path = Path(__file__).resolve().parents[1] / "render.yaml"
    config = yaml.safe_load(render_path.read_text(encoding="utf-8"))
    service = config["services"][0]

    assert service["plan"] == "free"
    assert service["runtime"] == "python"
    assert "uv sync --frozen --no-dev" in service["buildCommand"]
    assert service["startCommand"] == "uv run python -m research_agent.web_app"
    assert service["healthCheckPath"] == "/"

    env_map = {entry["key"]: entry for entry in service["envVars"]}
    assert "DEFAULT_MODEL" in env_map and "value" in env_map["DEFAULT_MODEL"]
    assert env_map["OPENROUTER_API_KEY"]["sync"] is False
    assert env_map["SEC_EDGAR_IDENTITY"]["sync"] is False


def test_format_filings_evaluated_label() -> None:
    live_memo = InvestmentMemo(
        ticker="AAPL",
        executive_summary="Summary.",
        overall_thesis_status="UNSPECIFIED",
        pillar_verdicts=[],
        key_financial_takeaways=["Takeaway"],
        recommended_follow_up_questions=["Question"],
        source_filings=[
            FilingAuditRecord(
                form="10-Q",
                filing_date="2026-07-31",
                period_of_report="2026-06-27",
                accession_number="0000320193-26-000077",
            ),
            FilingAuditRecord(
                form="8-K",
                filing_date="2026-07-30",
                period_of_report="2026-07-30",
                accession_number="0000320193-26-000074",
            ),
        ],
    )
    live_label = format_filings_evaluated_label(live_memo)
    assert live_label.startswith("Filings Evaluated — Source: sec_edgar |")
    assert "10-Q (Period: 2026-06-27 | Filed: 2026-07-31 | Accession: 0000320193-26-000077)" in live_label
    assert "8-K (Period: 2026-07-30 | Filed: 2026-07-30 | Accession: 0000320193-26-000074)" in live_label

    fixture_memo = InvestmentMemo(
        ticker="ACME",
        executive_summary="Sample.",
        overall_thesis_status="UNSPECIFIED",
        pillar_verdicts=[],
        key_financial_takeaways=["Takeaway"],
        recommended_follow_up_questions=["Question"],
        source_filings=[],
    )
    assert format_filings_evaluated_label(fixture_memo) == "Filings Evaluated — Source: local_fixture (ACME)"

    empty_live_memo = fixture_memo.model_copy(update={"ticker": "UNKNOWNCO"})
    assert format_filings_evaluated_label(empty_live_memo) == "Filings Evaluated — None recorded"


def test_capture_console_output_logs_and_streams() -> None:
    lines: list[str] = []
    root_logger = logging.getLogger()
    initial_handler_count = len(root_logger.handlers)
    ra_logger = logging.getLogger("research_agent.console_test")
    nicegui_logger = logging.getLogger("nicegui.server")
    parent_ra = logging.getLogger("research_agent")
    prior_ra_level = parent_ra.level

    with capture_console_output(lines.append):
        ra_logger.info("Fetching live SEC packet for AAPL")
        nicegui_logger.warning("Ignored nicegui internal warning")
        print("stdout hello")
        print("stderr warning", file=sys.stderr)
        sys.stdout.write("trailing partial")

    assert len(root_logger.handlers) == initial_handler_count
    assert parent_ra.level == prior_ra_level

    assert any(
        "INFO | research_agent.console_test | Fetching live SEC packet for AAPL" in line
        for line in lines
    )
    assert not any("nicegui.server" in line for line in lines)
    assert "stdout hello" in lines
    assert "stderr warning" in lines
    assert "trailing partial" in lines

    # Handler cleanup still holds on exception
    with pytest.raises(RuntimeError, match="boom"), capture_console_output(lines.append):
        raise RuntimeError("boom")
    assert len(root_logger.handlers) == initial_handler_count


def test_capture_console_output_isolates_concurrent_runs() -> None:
    """Simultaneous runs (including LangGraph worker threads) never cross-contaminate logs."""
    lines_a: list[str] = []
    lines_b: list[str] = []
    root_logger = logging.getLogger()
    initial_handler_count = len(root_logger.handlers)
    parent_ra = logging.getLogger("research_agent")
    prior_ra_level = parent_ra.level

    sample_fin_a = NormalizedFinancials(
        ticker="ACME",
        period="Q3 2026",
        gaap_operating_income=10.5,
        house_adjusted_ebit=10.5,
        house_free_cash_flow=-14.2,
        adjustments=[],
        accounting_red_flags=[],
    )
    sample_fin_b = sample_fin_a.model_copy(update={"ticker": "WIDG"})
    sample_ta_a = TranscriptAnalysis(
        ticker="ACME",
        overall_tone_shift="STABLE",
        signals=[],
        unanswered_analyst_questions=[],
    )
    sample_ta_b = sample_ta_a.model_copy(update={"ticker": "WIDG"})
    sample_diff_a = FilingDiffAnalysis(
        ticker="ACME",
        current_filing="10-Q",
        compared_filings=[],
        overall_diff_risk="NONE",
        signals=[],
        summary="A",
    )
    sample_diff_b = sample_diff_a.model_copy(update={"ticker": "WIDG", "summary": "B"})
    sample_memo_a = InvestmentMemo(
        ticker="ACME",
        executive_summary="A",
        overall_thesis_status="INTACT",
        pillar_verdicts=[],
        key_financial_takeaways=["A"],
        recommended_follow_up_questions=["A?"],
    )
    sample_memo_b = sample_memo_a.model_copy(update={"ticker": "WIDG", "executive_summary": "B"})

    overlap_barrier = threading.Barrier(2, timeout=5)
    ra_logger = logging.getLogger("research_agent.concurrent_test")

    def _make_llm(label: str, fin: Any, ta: Any, diff: Any, memo: Any) -> Any:
        class _FakeLLM:
            model_name = f"model-{label}"

            def with_structured_output(self, schema: type[BaseModel], **_kwargs: Any) -> Any:
                class _Runner:
                    def invoke(self, _messages: list[Any]) -> BaseModel:
                        ra_logger.info("USER_%s running %s", label, schema.__name__)
                        print(f"STDOUT_{label}_{schema.__name__}")
                        if schema is NormalizedFinancials:
                            overlap_barrier.wait()
                            return fin
                        if schema is TranscriptAnalysis:
                            return ta
                        if schema is FilingDiffAnalysis:
                            return diff
                        if schema is InvestmentMemo:
                            return memo
                        raise AssertionError(f"Unexpected schema {schema}")

                return _Runner()

        return _FakeLLM()

    errors: list[BaseException] = []

    def _worker(label: str, ticker: str, out: list[str], llm_obj: Any) -> None:
        try:
            _run_research_with_console(out.append, ticker, llm=llm_obj)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t_a = threading.Thread(
        target=_worker,
        args=(
            "ALPHA",
            "ACME",
            lines_a,
            _make_llm("ALPHA", sample_fin_a, sample_ta_a, sample_diff_a, sample_memo_a),
        ),
    )
    t_b = threading.Thread(
        target=_worker,
        args=(
            "BETA",
            "WIDG",
            lines_b,
            _make_llm("BETA", sample_fin_b, sample_ta_b, sample_diff_b, sample_memo_b),
        ),
    )
    t_a.start()
    t_b.start()
    t_a.join(timeout=10)
    t_b.join(timeout=10)

    assert errors == []
    assert len(root_logger.handlers) == initial_handler_count
    assert parent_ra.level == prior_ra_level

    joined_a = "\n".join(lines_a)
    joined_b = "\n".join(lines_b)
    assert "USER_ALPHA running NormalizedFinancials" in joined_a
    assert "STDOUT_ALPHA_InvestmentMemo" in joined_a
    assert "model-ALPHA" in joined_a
    assert "BETA" not in joined_a

    assert "USER_BETA running NormalizedFinancials" in joined_b
    assert "STDOUT_BETA_InvestmentMemo" in joined_b
    assert "model-BETA" in joined_b
    assert "ALPHA" not in joined_b


def test_resolve_reload_enabled_defaults_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "NICEGUI_RELOAD",
        "RENDER",
        "RENDER_SERVICE_ID",
        "RENDER_INSTANCE_ID",
        "K_SERVICE",
        "K_REVISION",
        "K_CONFIGURATION",
    ):
        monkeypatch.delenv(var, raising=False)
    assert resolve_reload_enabled() is True

    monkeypatch.setenv("RENDER", "true")
    assert resolve_reload_enabled() is False

    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.setenv("K_SERVICE", "investment-research-agent")
    assert resolve_reload_enabled() is False

    monkeypatch.setenv("NICEGUI_RELOAD", "true")
    assert resolve_reload_enabled() is True

    monkeypatch.delenv("K_SERVICE", raising=False)
    monkeypatch.setenv("NICEGUI_RELOAD", "false")
    assert resolve_reload_enabled() is False


def test_console_captures_token_bumps_retries_and_node_errors() -> None:
    console_lines: list[str] = []
    progress_events: list[tuple[int, str]] = []

    sample_fin = NormalizedFinancials(
        ticker="ACME",
        period="Q3 2026",
        gaap_operating_income=10.5,
        house_adjusted_ebit=10.5,
        house_free_cash_flow=-14.2,
        adjustments=[],
        accounting_red_flags=[],
    )
    sample_diff = FilingDiffAnalysis(
        ticker="ACME",
        current_filing="10-Q (Period 2026-09-30)",
        compared_filings=["10-Q (Period 2026-06-30)"],
        overall_diff_risk="MODERATE",
        signals=[],
        summary="Test diff summary.",
    )
    sample_memo = InvestmentMemo(
        ticker="ACME",
        executive_summary="Summary despite transcript error.",
        overall_thesis_status="UNSPECIFIED",
        pillar_verdicts=[],
        key_financial_takeaways=["Takeaway"],
        recommended_follow_up_questions=["Question"],
    )

    class _RetryingFailingLLM:
        def __init__(self, max_tokens: int = 8192) -> None:
            self.max_tokens = max_tokens

        def model_copy(self, *, update: dict[str, Any]) -> _RetryingFailingLLM:
            return _RetryingFailingLLM(max_tokens=update["max_tokens"])

        def with_structured_output(
            self, schema: type[BaseModel], *, method: str | None = None
        ) -> Any:
            parent = self

            class _Runner:
                def invoke(self, _messages: list[Any]) -> BaseModel:
                    if schema is NormalizedFinancials:
                        if parent.max_tokens == 8192:
                            raise RuntimeError(
                                "Could not parse response content as the length limit was reached"
                            )
                        return sample_fin
                    if schema is TranscriptAnalysis:
                        raise ValueError("Simulated transcript failure")
                    if schema is FilingDiffAnalysis:
                        return sample_diff
                    if schema is InvestmentMemo:
                        if method != "function_calling":
                            raise RuntimeError("json_schema strict additionalProperties rejected")
                        return sample_memo
                    raise AssertionError(f"Unexpected schema {schema}")

            return _Runner()

    state = _run_research_with_console(
        console_lines.append,
        "ACME",
        llm=_RetryingFailingLLM(max_tokens=8192),
        on_progress=lambda pct, msg: (
            progress_events.append((pct, msg)),
            console_lines.append(f"[{pct}%] {msg}"),
        ),
    )

    assert len(state["errors"]) == 1
    assert "transcript_analysis_node failed for 'ACME'" in state["errors"][0]

    combined = "\n".join(console_lines)
    assert "retrying with max_tokens=13192" in combined
    assert "retrying with method='function_calling'" in combined
    assert "transcript_analysis_node failed for 'ACME'" in combined
    assert "transcript_analysis_node finished with errors" in combined
    assert any("[financial_analysis_node] LLM:" in line for line in console_lines)
    assert any("[thesis_synthesis_node] LLM:" in line for line in console_lines)
    assert any(pct == 100 for pct, _ in progress_events)


def test_extract_filing_warnings_reads_audit_trail_warnings() -> None:
    warnings = extract_filing_warnings(
        {
            "ticker": "NVDA",
            "thesis_text": "",
            "financials": None,
            "transcript_analysis": None,
            "final_memo": None,
            "audit_trail": [
                "Ingested SEC 10-Q",
                "[WARNING] Latest earnings release Form 8-K has no 10-Q yet.",
            ],
            "errors": [],
        }
    )
    assert warnings == ["Latest earnings release Form 8-K has no 10-Q yet."]


def test_active_run_controller_lifecycle() -> None:
    controller = ActiveRunController()
    assert controller.active is False
    assert controller.cancel_event is None
    assert controller.request_abort() is False

    event = controller.start()
    assert isinstance(event, threading.Event)
    assert controller.active is True
    assert controller.cancel_event is event
    assert event.is_set() is False

    assert controller.request_abort() is True
    assert event.is_set() is True
    # Repeated abort clicks while already aborting are idempotent.
    assert controller.request_abort() is False

    controller.finish()
    assert controller.active is False
    assert controller.cancel_event is None
    assert controller.request_abort() is False


def test_abort_active_run_stops_pipeline_mid_execution() -> None:
    controller = ActiveRunController()
    cancel_event = controller.start()
    calls: list[str] = []
    console_lines: list[str] = []
    progress_events: list[tuple[int, str]] = []

    sample_fin = NormalizedFinancials(
        ticker="ACME",
        period="Q3 2026",
        gaap_operating_income=10.5,
        house_adjusted_ebit=10.5,
        house_free_cash_flow=-14.2,
        adjustments=[],
        accounting_red_flags=[],
    )
    sample_ta = TranscriptAnalysis(
        ticker="ACME",
        overall_tone_shift="STABLE",
        signals=[],
        unanswered_analyst_questions=[],
    )
    sample_diff = FilingDiffAnalysis(
        ticker="ACME",
        current_filing="10-Q (Period 2026-09-30)",
        compared_filings=[],
        overall_diff_risk="NONE",
        signals=[],
        summary="Test diff summary.",
    )

    class _AbortingOnFinancialLLM:
        def with_structured_output(
            self, schema: type[BaseModel], *, method: str | None = None
        ) -> Any:
            class _Runner:
                def invoke(self, _messages: list[Any]) -> BaseModel:
                    calls.append(schema.__name__)
                    if schema is NormalizedFinancials:
                        # Simulate user clicking the red Abort button during the run.
                        assert controller.request_abort() is True
                        return sample_fin
                    if schema is TranscriptAnalysis:
                        return sample_ta
                    if schema is FilingDiffAnalysis:
                        return sample_diff
                    raise AssertionError(
                        f"Downstream schema {schema.__name__} should not run after abort"
                    )

            return _Runner()

    # Pre-cancelled event aborts before any LLM call runs.
    pre_cancelled = threading.Event()
    pre_cancelled.set()
    with pytest.raises(ResearchCancelledError):
        _run_research_with_console(
            console_lines.append,
            "ACME",
            llm=_AbortingOnFinancialLLM(),
            cancel_event=pre_cancelled,
        )
    assert calls == []

    # Mid-run abort raises ResearchCancelledError and skips synthesis / fallback retries.
    with pytest.raises(ResearchCancelledError):
        _run_research_with_console(
            console_lines.append,
            "ACME",
            llm=_AbortingOnFinancialLLM(),
            on_progress=lambda pct, msg: progress_events.append((pct, msg)),
            cancel_event=cancel_event,
        )

    assert "NormalizedFinancials" in calls
    assert "InvestmentMemo" not in calls
    assert not any(pct == 100 for pct, _ in progress_events)

    controller.finish()
    assert controller.active is False


def test_markdown_default_extras_disables_middle_word_underscores() -> None:
    import markdown2
    from nicegui import ui

    assert ui.markdown.default_extras == {
        "fenced-code-blocks": None,
        "tables": None,
        "middle-word-em": False,
    }
    html = markdown2.markdown(
        "cash_flow_period_basis and 9M_YTD\n\n**Supporting:**\n\n- item 1\n- item 2",
        extras=ui.markdown.default_extras,
    )
    assert "<em>" not in html
    assert "cash_flow_period_basis" in html
    assert "<ul>" in html
    assert "<li>item 1</li>" in html


def test_idle_disconnect_defaults_overrides_and_script(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("IDLE_DISCONNECT_SECONDS", raising=False)
    assert resolve_idle_disconnect_seconds() == 900

    monkeypatch.setenv("IDLE_DISCONNECT_SECONDS", "1200")
    assert resolve_idle_disconnect_seconds() == 1200

    monkeypatch.setenv("IDLE_DISCONNECT_SECONDS", "0")
    assert resolve_idle_disconnect_seconds() == 0

    monkeypatch.setenv("IDLE_DISCONNECT_SECONDS", "not-a-number")
    assert resolve_idle_disconnect_seconds() == 900

    assert build_idle_disconnect_script(0) == ""
    script = build_idle_disconnect_script(900)
    assert "IDLE_TIMEOUT_MS = 900000" in script
    assert "15 minutes of inactivity" in script
    assert "window.socket.disconnect()" in script
    assert "__setResearchRunActive" in script


def test_reconnect_timeout_defaults_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RECONNECT_TIMEOUT_SECONDS", raising=False)
    assert resolve_reconnect_timeout_seconds() == 200.0

    monkeypatch.setenv("RECONNECT_TIMEOUT_SECONDS", "300")
    assert resolve_reconnect_timeout_seconds() == 300.0

    monkeypatch.setenv("RECONNECT_TIMEOUT_SECONDS", "12.5")
    assert resolve_reconnect_timeout_seconds() == 12.5

    monkeypatch.setenv("RECONNECT_TIMEOUT_SECONDS", "-5")
    assert resolve_reconnect_timeout_seconds() == 0.0

    monkeypatch.setenv("RECONNECT_TIMEOUT_SECONDS", "invalid")
    assert resolve_reconnect_timeout_seconds() == 200.0

