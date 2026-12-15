"""Unit tests for the modular transcript loader and provider abstraction."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from research_agent import graph
from research_agent.graph import run_research
from research_agent.schemas import (
    InvestmentMemo,
    NormalizedFinancials,
    TranscriptAnalysis,
    TranscriptSignal,
)
from research_agent.transcript_loader import (
    AlphaVantageTranscriptProvider,
    LocalTranscriptProvider,
    WebScraperTranscriptProvider,
    extract_transcript_period_and_date,
    get_transcript_provider,
    is_render_environment,
    load_transcript,
    load_transcript_with_metadata,
    should_cache_transcripts_locally,
)


def test_local_transcript_provider_resolves_md_txt_and_period(tmp_path: Path) -> None:
    (tmp_path / "MSFT.md").write_text("MSFT generic Q3 transcript", encoding="utf-8")
    (tmp_path / "MSFT_Q3_2026.txt").write_text("MSFT Q3 2026 specific transcript", encoding="utf-8")

    provider = LocalTranscriptProvider(transcripts_dir=tmp_path)
    assert provider.fetch_transcript("msft") == "MSFT generic Q3 transcript"
    assert provider.fetch_transcript("MSFT", period="Q3 2026") == "MSFT Q3 2026 specific transcript"
    assert provider.fetch_transcript("NVDA") is None


def test_load_transcript_priority_and_missing_graceful_fallback(tmp_path: Path) -> None:
    transcripts_dir = tmp_path / "transcripts"
    transcripts_dir.mkdir()
    (transcripts_dir / "AAPL.md").write_text("From transcripts dir", encoding="utf-8")

    explicit_file = tmp_path / "custom_call.txt"
    explicit_file.write_text("From explicit transcript_path", encoding="utf-8")

    # 1. Explicit transcript_text takes top priority
    assert (
        load_transcript(
            "AAPL",
            transcript_text="Explicit inline transcript",
            transcript_path=explicit_file,
            transcripts_dir=transcripts_dir,
        )
        == "Explicit inline transcript"
    )

    # 2. Explicit transcript_path beats directory lookup
    assert (
        load_transcript(
            "AAPL",
            transcript_path=explicit_file,
            transcripts_dir=transcripts_dir,
        )
        == "From explicit transcript_path"
    )

    # 3. Local fixture beats transcripts/ dir
    assert "Elena Vance" in load_transcript("ACME", transcripts_dir=transcripts_dir)

    # 4. Transcripts directory fallback for non-fixture ticker
    assert load_transcript("AAPL", transcripts_dir=transcripts_dir) == "From transcripts dir"

    # 5. Missing transcript returns empty string cleanly
    assert load_transcript("UNKNOWN_LIVE", transcripts_dir=transcripts_dir) == ""


def test_web_scraper_provider_stub_raises_not_implemented(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub = WebScraperTranscriptProvider()
    with pytest.raises(NotImplementedError, match="WebScraperTranscriptProvider not configured yet"):
        stub.fetch_transcript("MSFT")

    monkeypatch.setenv("TRANSCRIPT_PROVIDER", "scraper")
    provider = get_transcript_provider(transcripts_dir=tmp_path)
    assert isinstance(provider, WebScraperTranscriptProvider)

    with pytest.raises(NotImplementedError, match="WebScraperTranscriptProvider not configured yet"):
        load_transcript("MSFT", transcripts_dir=tmp_path)


def test_alpha_vantage_provider_extracts_turns_and_ignores_sentiment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    first_probe = True

    def _fake_get(url: str, *, params: dict[str, str], timeout: float) -> Any:
        nonlocal first_probe
        calls.append({"url": url, "params": params, "timeout": timeout})
        if first_probe:
            first_probe = False
            return SimpleNamespace(
                status_code=200,
                text="{}",
                json=lambda: {"symbol": "IBM", "quarter": params["quarter"], "transcript": []},
            )
        return SimpleNamespace(
            status_code=200,
            text="{}",
            json=lambda: {
                "symbol": "IBM",
                "quarter": params["quarter"],
                "transcript": [
                    {
                        "speaker": "Arvind Krishna",
                        "title": "Chairman and CEO",
                        "sentiment": 0.88,
                        "sentiment_label": "Bullish",
                        "content": "Hybrid cloud and AI demand accelerated.",
                    },
                    {
                        "speaker": "Toni Sacconaghi",
                        "title": "",
                        "sentiment": -0.25,
                        "content": "Can you discuss FCF seasonality?",
                    },
                ],
            },
        )

    monkeypatch.setattr("research_agent.transcript_loader.httpx.get", _fake_get)
    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "test-av-key")

    provider = get_transcript_provider("alpha_vantage", transcripts_dir=tmp_path)
    assert isinstance(provider, AlphaVantageTranscriptProvider)

    # Probes recent quarters when period is None
    transcript = load_transcript("ibm", transcripts_dir=tmp_path, provider="alpha_vantage")
    assert len(calls) == 2
    assert calls[0]["params"]["function"] == "EARNINGS_CALL_TRANSCRIPT"
    assert calls[0]["params"]["symbol"] == "IBM"
    assert calls[0]["params"]["apikey"] == "test-av-key"

    assert "**Arvind Krishna (Chairman and CEO):**" in transcript
    assert "Hybrid cloud and AI demand accelerated." in transcript
    assert "**Toni Sacconaghi:**" in transcript
    assert "Can you discuss FCF seasonality?" in transcript
    assert "sentiment" not in transcript.lower()
    assert "0.88" not in transcript
    assert "Bullish" not in transcript

    # Explicit period normalization ("Q3 2026" -> "2026Q3")
    calls.clear()
    explicit = provider.fetch_transcript("IBM", period="Q3 2026")
    assert explicit is not None
    assert calls[0]["params"]["quarter"] == "2026Q3"

    # Missing key degrades cleanly to ""
    monkeypatch.delenv("ALPHAVANTAGE_API_KEY", raising=False)
    assert load_transcript("IBM", transcripts_dir=tmp_path, provider="alpha_vantage") == ""


def test_alpha_vantage_pipeline_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "research_agent.transcript_loader.DEFAULT_TRANSCRIPTS_DIR",
        tmp_path,
    )
    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "test-av-key")

    def _fake_get(url: str, *, params: dict[str, str], timeout: float) -> Any:
        return SimpleNamespace(
            status_code=200,
            text="{}",
            json=lambda: {
                "symbol": "IBM",
                "quarter": params["quarter"],
                "transcript": [
                    {
                        "speaker": "James Kavanaugh",
                        "title": "SVP and CFO",
                        "sentiment": 0.42,
                        "content": "Software ARR grew 11% with strong free cash flow.",
                    }
                ],
            },
        )

    monkeypatch.setattr("research_agent.transcript_loader.httpx.get", _fake_get)
    monkeypatch.setattr(
        graph,
        "load_live_edgar_packet",
        lambda ticker, **_kw: {"filing_text": f"Live EDGAR packet for {ticker}", "source_filings": []},
    )

    financials = NormalizedFinancials(
        ticker="IBM",
        period="Q3 2026",
        gaap_operating_income=200.0,
        house_adjusted_ebit=200.0,
        house_free_cash_flow=250.0,
        adjustments=[],
        accounting_red_flags=[],
        extra_metrics={"revenue_millions": 1500.0},
    )
    transcript_analysis = TranscriptAnalysis(
        ticker="IBM",
        overall_tone_shift="STABLE",
        signals=[
            TranscriptSignal(
                topic="Software ARR",
                signal_type="BULLISH_CONFIRMATION",
                quote="Software ARR grew 11% with strong free cash flow.",
                speaker="James Kavanaugh (SVP and CFO)",
                analytical_implication="Confirms software growth durability.",
            )
        ],
        unanswered_analyst_questions=[],
    )
    memo = InvestmentMemo(
        ticker="IBM",
        executive_summary="Solid Q3 performance supported by Alpha Vantage transcript.",
        overall_thesis_status="UNSPECIFIED",
        pillar_verdicts=[],
        key_financial_takeaways=["House FCF was $250.0M."],
        recommended_follow_up_questions=["Break out organic Red Hat bookings growth."],
    )

    class _PipelineMockLLM:
        def __init__(self) -> None:
            self.transcript_prompts: list[str] = []
            self.memo_prompts: list[str] = []

        def with_structured_output(self, schema: type[BaseModel], **_kwargs: Any) -> Any:
            parent = self

            class _Runner:
                def invoke(self, messages: list[Any]) -> BaseModel:
                    joined = "\n".join(str(m.content) for m in messages)
                    if schema is NormalizedFinancials:
                        return financials
                    if schema is TranscriptAnalysis:
                        parent.transcript_prompts.append(joined)
                        return transcript_analysis
                    if schema is InvestmentMemo:
                        parent.memo_prompts.append(joined)
                        return memo
                    raise AssertionError(f"Unexpected schema {schema}")

            return _Runner()

    mock_llm = _PipelineMockLLM()
    final_state = run_research(
        "IBM",
        transcript_provider="alpha_vantage",
        llm=mock_llm,
    )

    assert final_state["errors"] == []
    assert final_state["transcript_analysis"] is not None
    assert final_state["transcript_metadata"] is not None
    assert final_state["transcript_metadata"].source == "alpha_vantage"
    assert final_state["transcript_metadata"].quarter is not None
    assert final_state["transcript_analysis"].transcript_quarter == final_state["transcript_metadata"].quarter
    assert final_state["final_memo"] is not None
    assert final_state["final_memo"].transcript_metadata == final_state["transcript_metadata"]
    assert any("Evaluated earnings transcript" in entry for entry in final_state["audit_trail"])
    assert "Earnings Transcript Provenance" in mock_llm.memo_prompts[0]
    assert len(mock_llm.transcript_prompts) == 1
    assert "James Kavanaugh (SVP and CFO)" in mock_llm.transcript_prompts[0]
    assert "Software ARR grew 11% with strong free cash flow." in mock_llm.transcript_prompts[0]
    assert "0.42" not in mock_llm.transcript_prompts[0]


def test_extract_transcript_period_and_date_and_fixture_metadata() -> None:
    assert extract_transcript_period_and_date(
        "# Acme\n## Q3 2026 Earnings Call Transcript — October 29, 2026"
    ) == ("Q3 2026", "2026-10-29")

    assert extract_transcript_period_and_date(
        "# Palo Alto Networks, Inc. (PANW) Q1 2027 Earnings Call Transcript\n> Q1: 2026-11-18"
    ) == ("Q1 2027", "2026-11-18")

    assert extract_transcript_period_and_date(
        "# AAPL - 2026Q4 Earnings Call Transcript"
    ) == ("2026Q4", None)

    acme_text, acme_meta = load_transcript_with_metadata("ACME")
    assert "Elena Vance" in acme_text
    assert acme_meta is not None
    assert acme_meta.source == "fixture"
    assert acme_meta.quarter == "Q3 2026"
    assert acme_meta.transcript_date == "2026-10-29"
    assert acme_meta.reference == "acme_corp/earnings_transcript.md"


def test_targeted_quarter_lookup_reduces_alpha_vantage_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Passing EDGAR period_of_report + fiscal_quarter avoids blind 4-quarter probing."""
    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "test-av-key")
    monkeypatch.setattr(
        "research_agent.transcript_loader.DEFAULT_TRANSCRIPTS_DIR",
        tmp_path,
    )

    queried_quarters: list[str] = []

    def _fake_get(url: str, *, params: dict[str, str], timeout: float) -> Any:
        queried_quarters.append(params["quarter"])
        # For AAPL off-calendar test: 2026Q3 empty, 2026Q2 hits
        if params["symbol"] == "AAPL" and params["quarter"] == "2026Q3":
            return SimpleNamespace(status_code=200, text="{}", json=lambda: {"transcript": []})
        return SimpleNamespace(
            status_code=200,
            text="{}",
            json=lambda: {
                "symbol": params["symbol"],
                "quarter": params["quarter"],
                "date": "2026-10-22",
                "transcript": [
                    {"speaker": "CFO", "title": "CFO", "content": "Strong Q3 revenue."}
                ],
            },
        )

    monkeypatch.setattr("research_agent.transcript_loader.httpx.get", _fake_get)
    monkeypatch.setattr(
        graph,
        "load_live_edgar_packet",
        lambda ticker, **_kw: {
            "filing_text": f"Live EDGAR packet for {ticker}",
            "source_filings": [],
            "period_of_report": "2026-09-30",
            "fiscal_quarter": "2026Q3",
        },
    )

    sample_fin = NormalizedFinancials(
        ticker="IBM",
        period="Q3 2026",
        gaap_operating_income=200.0,
        house_adjusted_ebit=200.0,
        house_free_cash_flow=250.0,
        adjustments=[],
        accounting_red_flags=[],
    )
    sample_ta = TranscriptAnalysis(
        ticker="IBM",
        overall_tone_shift="STABLE",
        signals=[],
        unanswered_analyst_questions=[],
    )
    sample_memo = InvestmentMemo(
        ticker="IBM",
        executive_summary="Summary.",
        overall_thesis_status="UNSPECIFIED",
        pillar_verdicts=[],
        key_financial_takeaways=["Takeaway"],
        recommended_follow_up_questions=["Question"],
    )

    class _MockLLM:
        def with_structured_output(self, schema: type[BaseModel], **_kwargs: Any) -> Any:
            class _Runner:
                def invoke(self, _messages: list[Any]) -> BaseModel:
                    if schema is NormalizedFinancials:
                        return sample_fin
                    if schema is TranscriptAnalysis:
                        return sample_ta
                    if schema is InvestmentMemo:
                        return sample_memo
                    raise AssertionError(schema)

            return _Runner()

    run_research("IBM", transcript_provider="alpha_vantage", llm=_MockLLM())
    assert queried_quarters == ["2026Q3"]

    # Off-calendar issuer tries fiscal quarter first, then calendar quarter (max 2 calls, never 4)
    queried_quarters.clear()
    text, meta = load_transcript_with_metadata(
        "AAPL",
        period="2026Q3",
        alternate_periods=["2026-06-27"],
        transcripts_dir=tmp_path,
        provider="alpha_vantage",
    )
    assert "Strong Q3 revenue." in text
    assert meta is not None
    assert queried_quarters == ["2026Q3", "2026Q2"]


def test_local_transcript_caching_works_locally_and_disabled_on_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Alpha Vantage transcripts cache locally in transcripts/.cache but never on Render."""
    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", "test-av-key")
    for var in ("RENDER", "RENDER_SERVICE_ID", "RENDER_INSTANCE_ID", "TRANSCRIPT_CACHE_LOCAL"):
        monkeypatch.delenv(var, raising=False)

    # Outside pytest & outside Render -> local caching enabled by default
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    assert is_render_environment() is False
    assert should_cache_transcripts_locally() is True

    calls: list[str] = []

    def _fake_get(url: str, *, params: dict[str, str], timeout: float) -> Any:
        calls.append(params["quarter"])
        return SimpleNamespace(
            status_code=200,
            text="{}",
            json=lambda: {
                "symbol": params["symbol"],
                "quarter": params["quarter"],
                "date": "2026-10-22",
                "transcript": [
                    {"speaker": "CEO", "title": "CEO", "content": "Cached call remarks."}
                ],
            },
        )

    monkeypatch.setattr("research_agent.transcript_loader.httpx.get", _fake_get)

    # 1. Local run fetches once and caches to .cache/IBM_2026Q3.md
    text1, meta1 = load_transcript_with_metadata(
        "IBM",
        period="2026Q3",
        transcripts_dir=tmp_path,
        provider="alpha_vantage",
    )
    assert calls == ["2026Q3"]
    assert "Cached call remarks." in text1
    assert meta1 is not None and meta1.source == "alpha_vantage"
    cache_file = tmp_path / ".cache" / "IBM_2026Q3.md"
    assert cache_file.is_file()

    # 2. Second local run for same ticker & quarter hits cache with ZERO Alpha Vantage calls
    calls.clear()
    text2, meta2 = load_transcript_with_metadata(
        "IBM",
        period="2026-09-30",
        transcripts_dir=tmp_path,
        provider="alpha_vantage",
    )
    assert calls == []
    assert text2 == text1
    assert meta2 is not None and meta2.source == "local_cache"

    # 3. Different quarter does NOT hit stale Q3 cache
    calls.clear()
    load_transcript_with_metadata(
        "IBM",
        period="2026Q4",
        transcripts_dir=tmp_path,
        provider="alpha_vantage",
    )
    assert calls == ["2026Q4"]

    # 4. On Render (RENDER=true), caching is strictly disabled (neither reads nor writes cache)
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("TRANSCRIPT_CACHE_LOCAL", "true")
    assert is_render_environment() is True
    assert should_cache_transcripts_locally(cache_locally=True) is False

    calls.clear()
    text_render, meta_render = load_transcript_with_metadata(
        "IBM",
        period="2026Q3",
        transcripts_dir=tmp_path,
        provider="alpha_vantage",
        cache_locally=True,
    )
    assert calls == ["2026Q3"]  # Ignored local cache on Render and queried API
    assert "Cached call remarks." in text_render
    assert meta_render is not None and meta_render.source == "alpha_vantage"

    calls.clear()
    load_transcript_with_metadata(
        "MSFT",
        period="2026Q3",
        transcripts_dir=tmp_path,
        provider="alpha_vantage",
    )
    assert calls == ["2026Q3"]
    assert not (tmp_path / ".cache" / "MSFT_2026Q3.md").exists()
