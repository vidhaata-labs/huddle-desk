import logging

import pytest
from langchain_core.messages import AIMessage

from huddle_desk import config, nodes
from huddle_desk.config import Settings
from huddle_desk.search import run_search


def test_settings_log_summary_never_contains_keys(monkeypatch, caplog):
    monkeypatch.setenv("GROQ_API_KEY", "sekret-groq-value")
    monkeypatch.setattr(config, "load_dotenv", lambda *a, **k: None)
    config.get_settings.cache_clear()
    with caplog.at_level(logging.INFO):
        config.get_settings()
    assert "sekret-groq-value" not in caplog.text
    assert "llm_provider=" in caplog.text
    assert "laya_early_stop=" in caplog.text
    assert "laya_source_filter=" in caplog.text
    config.get_settings.cache_clear()


def test_search_query_logged_only_at_debug(monkeypatch, caplog):
    class Ok:
        def invoke(self, args): return [{"url": "u", "content": "c"}]
    from huddle_desk import search
    monkeypatch.setattr(search, "SEARCH_TOOLS", {"tavily": Ok()})
    settings = Settings.from_env({"SEARCH_PROVIDERS": "tavily"})
    with caplog.at_level(logging.INFO, logger="huddle_desk.search"):
        run_search("needle-query", settings)
    assert "needle-query" not in caplog.text
    with caplog.at_level(logging.DEBUG, logger="huddle_desk.search"):
        run_search("needle-query", settings)
    assert "needle-query" in caplog.text


class _Chat:
    def with_thinking_mode(self, enabled):
        return self

    def bind(self, **kwargs):
        return self

    def invoke(self, messages):
        return AIMessage(content="intro text")


def test_node_start_and_finish_are_logged(monkeypatch, caplog):
    monkeypatch.setattr(nodes, "_chat_model", lambda: _Chat())
    with caplog.at_level(logging.INFO, logger="huddle_desk.nodes"):
        nodes.write_introduction({"topic": "t", "memos": []})
    assert "node write_introduction: start" in caplog.text
    assert "node write_introduction: done" in caplog.text


def test_node_error_is_logged_and_reraised(monkeypatch, caplog):
    class Broken(_Chat):
        def invoke(self, messages):
            raise RuntimeError("model exploded")
    monkeypatch.setattr(nodes, "_chat_model", lambda: Broken())
    with caplog.at_level(logging.ERROR, logger="huddle_desk.nodes"):
        with pytest.raises(RuntimeError, match="model exploded"):
            nodes.write_introduction({"topic": "t", "memos": []})
    assert any(r.levelno == logging.ERROR and "write_introduction" in r.getMessage() for r in caplog.records)


def test_human_review_pause_is_not_logged_as_error(monkeypatch, caplog):
    from langgraph.errors import GraphInterrupt
    def pause(value):
        raise GraphInterrupt(())
    monkeypatch.setattr(nodes, "interrupt", pause)
    with caplog.at_level(logging.ERROR, logger="huddle_desk.nodes"):
        with pytest.raises(GraphInterrupt):
            nodes.review_analysts({"analysts": []})
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
