import pytest
from pathlib import Path
from huddle_desk import config
from huddle_desk.config import ConfigError, Settings


def test_defaults():
    s = Settings.from_env({})
    assert s.llm_provider == "nvidia"
    assert s.nvidia_model == "nvidia/nemotron-3-ultra-550b-a55b"
    assert s.google_model == "gemini-3.8-flash"
    assert s.groq_model == "openai/gpt-oss-120b"
    assert s.llm_temperature == 0.0
    assert s.llm_timeout == 180.0
    assert s.section_thinking_enabled is False
    assert s.section_max_tokens == 4096
    assert s.report_max_tokens == 8192
    assert s.search_providers == ("tavily", "crw")
    assert s.search_max_results == 3
    assert s.crw_api_url is None
    assert s.default_max_analysts == 3
    assert s.max_turns == 2
    assert s.log_level == "INFO"
    assert s.log_dir == Path("logs")
    assert s.log_retention_days == 7


def test_provider_names_are_normalized():
    s = Settings.from_env({"LLM_PROVIDER": " Groq ", "SEARCH_PROVIDERS": "Tavily, CRW,"})
    assert s.llm_provider == "groq"
    assert s.search_providers == ("tavily", "crw")


def test_unknown_llm_provider_raises():
    with pytest.raises(ConfigError, match="openai"):
        Settings.from_env({"LLM_PROVIDER": "openai"})


def test_unknown_search_provider_raises():
    with pytest.raises(ConfigError, match="bing"):
        Settings.from_env({"SEARCH_PROVIDERS": "tavily,bing"})


def test_empty_search_providers_raises():
    with pytest.raises(ConfigError):
        Settings.from_env({"SEARCH_PROVIDERS": " , "})


def test_invalid_log_level_raises():
    with pytest.raises(ConfigError, match="LOUD"):
        Settings.from_env({"LOG_LEVEL": "LOUD"})


def test_numbers_and_booleans_parse():
    s = Settings.from_env({"LLM_TEMPERATURE": "0.2", "SECTION_MAX_TOKENS": "2048", "SECTION_THINKING_ENABLED": "TRUE"})
    assert s.llm_temperature == 0.2
    assert s.section_max_tokens == 2048
    assert s.section_thinking_enabled is True


def test_dotenv_loaded_once(monkeypatch):
    calls = []
    monkeypatch.setattr(config, "load_dotenv", lambda *a, **k: calls.append(1))
    monkeypatch.setattr(config, "configure_logging", lambda settings: None, raising=False)
    config.get_settings.cache_clear()
    config.get_settings()
    config.get_settings()
    assert len(calls) == 1
    config.get_settings.cache_clear()


@pytest.mark.parametrize("name,value", [
    ("LLM_TEMPERATURE", "hot"),
    ("LLM_TIMEOUT", "long"),
    ("SECTION_MAX_TOKENS", "many"),
    ("REPORT_MAX_TOKENS", "x"),
    ("SEARCH_MAX_RESULTS", "x"),
    ("DEFAULT_MAX_ANALYSTS", "x"),
    ("MAX_TURNS", "x"),
    ("LOG_RETENTION_DAYS", "x"),
])
def test_non_numeric_setting_raises_config_error(name, value):
    with pytest.raises(ConfigError, match=name):
        Settings.from_env({name: value})


def test_laya_defaults():
    s = Settings.from_env({})
    assert s.laya_model == "convaiinnovations/laya"
    assert s.laya_device == "auto"
    assert s.laya_approval_min_confidence == 0.7
    assert s.laya_early_stop is False
    assert s.laya_early_stop_min_confidence == 0.7
    assert s.laya_source_filter is False
    assert s.laya_source_min_relevance == 0.25


def test_laya_thresholds_accept_the_ends_of_the_range():
    s = Settings.from_env({"LAYA_APPROVAL_MIN_CONFIDENCE": "0", "LAYA_SOURCE_MIN_RELEVANCE": "1"})
    assert s.laya_approval_min_confidence == 0.0
    assert s.laya_source_min_relevance == 1.0


@pytest.mark.parametrize("name", [
    "LAYA_APPROVAL_MIN_CONFIDENCE", "LAYA_EARLY_STOP_MIN_CONFIDENCE", "LAYA_SOURCE_MIN_RELEVANCE",
])
@pytest.mark.parametrize("value", ["1.5", "-0.1", "high"])
def test_laya_threshold_out_of_range_raises(name, value):
    with pytest.raises(ConfigError, match=name):
        Settings.from_env({name: value})


def test_laya_switches_and_device_parse():
    s = Settings.from_env({"LAYA_EARLY_STOP": "TRUE", "LAYA_SOURCE_FILTER": "true", "LAYA_DEVICE": " CPU "})
    assert s.laya_early_stop is True and s.laya_source_filter is True and s.laya_device == "cpu"


@pytest.mark.parametrize("name,value", [("LAYA_EARLY_STOP", "maybe"), ("LAYA_DEVICE", "tpu")])
def test_bad_laya_switch_or_device_raises(name, value):
    with pytest.raises(ConfigError, match=name):
        Settings.from_env({name: value})
