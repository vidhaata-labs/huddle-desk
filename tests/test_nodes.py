import pytest
from langchain_core.messages import AIMessage, SystemMessage
from huddle_desk import nodes
from huddle_desk.config import get_settings


def test_assemble_report_removes_only_the_heading():
    state = {
        "content": "## Insights\n\nBody [1]\n\n## Sources\n[1] x",
        "introduction": "# Intro",
        "conclusion": "## Conclusion\nEnd",
    }
    report = nodes.assemble_report(state)["final_report"]
    assert "## Insights" not in report
    assert "Body [1]" in report
    assert report.rstrip().endswith("[1] x")


def test_assemble_report_keeps_the_end_of_a_body_that_ends_in_heading_letters():
    # strip() removes any of #, space, I, n, s, i, g, h, t from both ends, so the old code cut "thing" to "thin".
    state = {
        "content": "## Insights\n\nThe costs are rising, and the fleet sets the thing",
        "introduction": "I",
        "conclusion": "C",
    }
    report = nodes.assemble_report(state)["final_report"]
    assert "sets the thing" in report


class RecordingChat:
    def __init__(self):
        self.seen = None

    def with_thinking_mode(self, enabled):
        return self

    def bind(self, **kwargs):
        return self

    def invoke(self, messages):
        self.seen = messages
        return AIMessage(content="intro")


def test_introduction_uses_a_system_message(monkeypatch):
    chat = RecordingChat()
    monkeypatch.setattr(nodes, "_chat_model", lambda: chat)
    nodes.write_introduction({"topic": "t", "memos": []})
    assert isinstance(chat.seen[0], SystemMessage)


class _PanelChat:
    """Fake chat model whose structured output records the system prompt it was given."""

    def __init__(self):
        self.system = None

    def with_structured_output(self, schema):
        chat = self

        class _Structured:
            def invoke(self, messages):
                chat.system = messages[0].content
                return schema(analysts=[])

        return _Structured()


def test_generate_analysts_uses_default_when_input_omits_max_analysts(monkeypatch):
    from huddle_desk import config
    monkeypatch.setenv("DEFAULT_MAX_ANALYSTS", "4")
    config.get_settings.cache_clear()
    chat = _PanelChat()
    monkeypatch.setattr(nodes, "_chat_model", lambda: chat)
    nodes.generate_analysts({"topic": "t"})
    assert "top 4 themes" in chat.system
    config.get_settings.cache_clear()


def test_generate_analysts_prefers_input_max_analysts(monkeypatch):
    from huddle_desk import config
    monkeypatch.setenv("DEFAULT_MAX_ANALYSTS", "4")
    config.get_settings.cache_clear()
    chat = _PanelChat()
    monkeypatch.setattr(nodes, "_chat_model", lambda: chat)
    nodes.generate_analysts({"topic": "t", "max_analysts": 2})
    assert "top 2 themes" in chat.system
    config.get_settings.cache_clear()


class _ReportChat:
    """Fake NVIDIA-style chat model for write_report: records thinking and token-cap settings."""

    def __init__(self, text):
        self.text = text
        self.calls = []

    def with_thinking_mode(self, enabled):
        self.calls.append(("thinking", enabled))
        return self

    def bind(self, **kwargs):
        self.calls.append(("bind", kwargs))
        return self

    def invoke(self, messages):
        from langchain_core.messages import AIMessage
        return AIMessage(content=self.text)


def test_write_report_uses_report_token_cap_and_thinking_off(monkeypatch):
    from huddle_desk import config
    monkeypatch.setenv("LLM_PROVIDER", "nvidia")
    config.get_settings.cache_clear()
    chat = _ReportChat("## Insights\n\nA report body.")
    monkeypatch.setattr(nodes, "_chat_model", lambda: chat)
    out = nodes.write_report({"topic": "t", "memos": ["m1"]})
    assert ("thinking", False) in chat.calls
    assert ("bind", {"max_completion_tokens": 8192}) in chat.calls
    assert out["content"] == "## Insights\n\nA report body."
    config.get_settings.cache_clear()


def test_write_report_fails_loudly_on_empty_body(monkeypatch):
    from huddle_desk import config
    monkeypatch.setenv("LLM_PROVIDER", "nvidia")
    config.get_settings.cache_clear()
    monkeypatch.setattr(nodes, "_chat_model", lambda: _ReportChat(""))
    with pytest.raises(RuntimeError, match="empty"):
        nodes.write_report({"topic": "t", "memos": ["m1"]})
    config.get_settings.cache_clear()


@pytest.mark.parametrize(
    "node,state",
    [
        (nodes.generate_question, {"analyst": {"affiliation": "X", "name": "A", "role": "R", "description": "D"}, "messages": []}),
        (nodes.generate_answer, {"analyst": {"affiliation": "X", "name": "A", "role": "R", "description": "D"}, "messages": [], "search_results": []}),
        (nodes.write_introduction, {"topic": "t", "memos": []}),
        (nodes.write_conclusion, {"topic": "t", "memos": []}),
    ],
)
def test_prose_steps_turn_thinking_off_and_set_a_token_cap(monkeypatch, node, state):
    # NVIDIA's default cap also covers hidden reasoning, which left interview answers empty.
    monkeypatch.setenv("LLM_PROVIDER", "nvidia")
    monkeypatch.setenv("SECTION_THINKING_ENABLED", "false")
    monkeypatch.setenv("SECTION_MAX_TOKENS", "4096")
    get_settings.cache_clear()
    chat = _ReportChat("text")
    monkeypatch.setattr(nodes, "_chat_model", lambda: chat)
    node(state)
    assert ("thinking", False) in chat.calls
    assert ("bind", {"max_completion_tokens": 4096}) in chat.calls
