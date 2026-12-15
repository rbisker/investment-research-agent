from pathlib import Path

import pytest
from dotenv import load_dotenv

_ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(_ROOT_DIR / ".env", override=False)


@pytest.fixture
def live_openrouter_api_key() -> str:
    """Return OPENROUTER_API_KEY if set, or skip live LLM integration tests."""
    import os

    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key:
        pytest.skip("OPENROUTER_API_KEY not set; skipping live OpenRouter test.")
    return key