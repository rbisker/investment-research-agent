"""Unit tests for the modular transcript loader and provider abstraction."""

from __future__ import annotations

from pathlib import Path

import pytest

from research_agent.transcript_loader import (
    LocalTranscriptProvider,
    WebScraperTranscriptProvider,
    get_transcript_provider,
    load_transcript,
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
