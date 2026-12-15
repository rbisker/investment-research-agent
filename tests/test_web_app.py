"""Unit tests for the NiceGUI web app helpers and Render deployment blueprint."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from research_agent.schemas import (
    FilingAuditRecord,
    InvestmentMemo,
    NormalizedFinancials,
    ResearchState,
    TranscriptAuditRecord,
)
from research_agent.web_app import (
    LIVE_MODE_LABEL,
    SAMPLE_COMPANIES,
    SAMPLE_MODE_LABEL,
    build_run_research_kwargs,
    decode_transcript_upload,
    format_filings_evaluated_label,
    is_sample_mode,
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
