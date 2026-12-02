from langchain_core.messages import AIMessage, SystemMessage
from huddle_desk import nodes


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
