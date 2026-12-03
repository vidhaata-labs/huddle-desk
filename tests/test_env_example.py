from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPECTED = {
    "LLM_PROVIDER", "NVIDIA_MODEL", "GOOGLE_MODEL", "GROQ_MODEL", "LLM_TEMPERATURE", "LLM_TIMEOUT",
    "SECTION_THINKING_ENABLED", "SECTION_MAX_TOKENS", "SEARCH_PROVIDERS", "SEARCH_MAX_RESULTS",
    "REPORT_MAX_TOKENS", "CRW_API_URL", "DEFAULT_MAX_ANALYSTS", "MAX_TURNS", "LOG_LEVEL", "LOG_DIR", "LOG_RETENTION_DAYS",
    "NVIDIA_API_KEY", "GROQ_API_KEY", "GOOGLE_API_KEY", "TAVILY_API_KEY", "CRW_API_KEY",
    "LANGSMITH_TRACING", "LANGSMITH_ENDPOINT", "LANGSMITH_API_KEY", "LANGSMITH_AGENT_ID", "LANGSMITH_AGENT_ENVIRONMENT",
    "LAYA_MODEL", "LAYA_DEVICE", "LAYA_APPROVAL_MIN_CONFIDENCE", "LAYA_EARLY_STOP", "LAYA_EARLY_STOP_MIN_CONFIDENCE",
    "LAYA_SOURCE_FILTER", "LAYA_SOURCE_MIN_RELEVANCE",
}


def _keys():
    return {
        line.split("=", 1)[0].strip()
        for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
        if "=" in line and not line.lstrip().startswith("#")
    }


def test_every_setting_is_listed():
    assert EXPECTED <= _keys()


def test_api_key_values_are_blank():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")
    for key in ("NVIDIA_API_KEY", "GROQ_API_KEY", "GOOGLE_API_KEY", "TAVILY_API_KEY", "CRW_API_KEY", "LANGSMITH_API_KEY"):
        assert f"{key}=\n" in text or text.rstrip().endswith(f"{key}=")
