import logging
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from huddle_desk.config import ConfigError, Settings
from huddle_desk import llm


class RecordingModel:
    """Fake chat model: records the calls made on it."""
    def __init__(self):
        self.calls = []

    def with_thinking_mode(self, enabled):
        self.calls.append(("thinking", enabled))
        return self

    def bind(self, **kwargs):
        self.calls.append(("bind", kwargs))
        return self

    def invoke(self, messages):
        self.calls.append(("invoke", len(messages)))
        return AIMessage(content="ok")


def test_missing_key_raises_before_building(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    settings = Settings.from_env({"LLM_PROVIDER": "groq"})
    llm.get_llm.cache_clear()
    with pytest.raises(ConfigError, match="GROQ_API_KEY"):
        llm.get_llm(settings)


def test_each_provider_builds_with_its_class():
    from langchain_nvidia_ai_endpoints import ChatNVIDIA
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_groq import ChatGroq
    llm.get_llm.cache_clear()
    keys = {"NVIDIA_API_KEY": "fake", "GOOGLE_API_KEY": "fake", "GROQ_API_KEY": "fake"}
    assert isinstance(llm.get_llm(Settings.from_env({"LLM_PROVIDER": "nvidia", **keys})), ChatNVIDIA)
    assert isinstance(llm.get_llm(Settings.from_env({"LLM_PROVIDER": "google", **keys})), ChatGoogleGenerativeAI)
    assert isinstance(llm.get_llm(Settings.from_env({"LLM_PROVIDER": "groq", **keys})), ChatGroq)


def test_nvidia_section_turns_thinking_off_and_caps_tokens():
    model = RecordingModel()
    settings = Settings.from_env({"LLM_PROVIDER": "nvidia", "SECTION_MAX_TOKENS": "1234"})
    llm.invoke_writer(model, [HumanMessage(content="x")], settings)
    assert ("thinking", False) in model.calls
    assert ("bind", {"max_completion_tokens": 1234}) in model.calls


def test_thinking_requested_on_groq_logs_warning_and_is_ignored(caplog):
    model = RecordingModel()
    settings = Settings.from_env({"LLM_PROVIDER": "groq", "SECTION_THINKING_ENABLED": "true"})
    with caplog.at_level(logging.WARNING, logger="huddle_desk.llm"):
        llm.invoke_writer(model, [HumanMessage(content="x")], settings)
    assert not any(c[0] == "thinking" for c in model.calls)
    assert any("thinking" in r.message.lower() for r in caplog.records)


def test_writer_accepts_an_explicit_token_cap():
    model = RecordingModel()
    settings = Settings.from_env({"LLM_PROVIDER": "nvidia", "SECTION_MAX_TOKENS": "1234"})
    llm.invoke_writer(model, [HumanMessage(content="x")], settings, max_tokens=8192)
    assert ("bind", {"max_completion_tokens": 8192}) in model.calls


def test_request_timeout_reaches_every_provider():
    keys = {"NVIDIA_API_KEY": "fake", "GOOGLE_API_KEY": "fake", "GROQ_API_KEY": "fake", "LLM_TIMEOUT": "240"}
    llm.get_llm.cache_clear()
    assert llm.get_llm(Settings.from_env({"LLM_PROVIDER": "nvidia", **keys}))._client.timeout == 240
    assert llm.get_llm(Settings.from_env({"LLM_PROVIDER": "google", **keys})).timeout == 240
    assert llm.get_llm(Settings.from_env({"LLM_PROVIDER": "groq", **keys})).request_timeout == 240
