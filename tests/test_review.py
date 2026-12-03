from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from huddle_desk import decisions, nodes
from huddle_desk.decisions import ApprovalDecision
from huddle_desk.graphs.analyst_review import analyst_builder
from huddle_desk.nodes import CLARIFY_QUESTION, REVIEW_INSTRUCTIONS
from huddle_desk.objects import Analyst, AnalystPanel


class PanelModel:
    """Fake chat model that records each system prompt."""

    def __init__(self):
        self.prompts = []

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        self.prompts.append(messages[0].content)
        analyst = Analyst(affiliation="A", name=f"Analyst {len(self.prompts)}", role="R", description="D")
        return AnalystPanel(analysts=[analyst])


class ScriptedApproval:
    """Fake for decisions.read_approval: maps a reply to an outcome and records each call."""

    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.calls = []

    def __call__(self, reply):
        self.calls.append(reply)
        return ApprovalDecision(self.outcomes[reply], 1.0)


def _setup(monkeypatch, outcomes):
    model = PanelModel()
    fake = ScriptedApproval(outcomes)
    monkeypatch.setattr(nodes, "_chat_model", lambda: model)
    monkeypatch.setattr(decisions, "read_approval", fake)
    app = analyst_builder.compile(checkpointer=MemorySaver())
    return app, model, fake


def _config(name="t"):
    return {"configurable": {"thread_id": name}}


def test_unclear_reply_asks_again_with_clarify_question(monkeypatch):
    app, model, fake = _setup(monkeypatch, {"hmm": "unsure", "approve": "approve"})
    config = _config()
    app.invoke({"topic": "t", "max_analysts": 1}, config)

    out = app.invoke(Command(resume="hmm"), config)
    assert out["__interrupt__"][0].value["question"] == CLARIFY_QUESTION

    app.invoke(Command(resume="approve"), config)
    assert app.get_state(config).next == ()
    assert len(model.prompts) == 1


def test_two_unclear_replies_in_a_row_keep_asking_then_approve(monkeypatch):
    app, model, fake = _setup(monkeypatch, {"hmm": "unsure", "uh": "unsure", "approve": "approve"})
    config = _config()
    app.invoke({"topic": "t", "max_analysts": 1}, config)

    out = app.invoke(Command(resume="hmm"), config)
    assert out["__interrupt__"][0].value["question"] == CLARIFY_QUESTION

    out = app.invoke(Command(resume="uh"), config)
    assert out["__interrupt__"][0].value["question"] == CLARIFY_QUESTION

    app.invoke(Command(resume="approve"), config)
    assert app.get_state(config).next == ()
    assert len(model.prompts) == 1


def test_revise_reply_regenerates_with_feedback(monkeypatch):
    app, model, fake = _setup(monkeypatch, {"add a regulator": "revise"})
    config = _config()
    app.invoke({"topic": "t", "max_analysts": 1}, config)

    out = app.invoke(Command(resume="add a regulator"), config)
    assert "__interrupt__" in out
    assert len(model.prompts) == 2
    assert "add a regulator" in model.prompts[1]


def test_approve_reply_finishes(monkeypatch):
    app, model, fake = _setup(monkeypatch, {"looks good": "approve"})
    config = _config()
    app.invoke({"topic": "t", "max_analysts": 1}, config)

    app.invoke(Command(resume="looks good"), config)
    assert app.get_state(config).next == ()
    assert len(model.prompts) == 1


def test_whitespace_reply_approves_without_laya(monkeypatch):
    app, model, fake = _setup(monkeypatch, {})
    config = _config()
    app.invoke({"topic": "t", "max_analysts": 1}, config)

    app.invoke(Command(resume="   "), config)
    assert app.get_state(config).next == ()
    assert fake.calls == []


def test_non_string_resume_approves_without_laya(monkeypatch):
    app, model, fake = _setup(monkeypatch, {})
    for name, value in (("dict", {"ok": True}), ("list", ["yes"]), ("int", 0)):
        config = _config(name)
        app.invoke({"topic": "t", "max_analysts": 1}, config)
        app.invoke(Command(resume=value), config)
        assert app.get_state(config).next == ()
    assert fake.calls == []


def test_first_interrupt_uses_new_instructions(monkeypatch):
    app, model, fake = _setup(monkeypatch, {})
    out = app.invoke({"topic": "t", "max_analysts": 1}, _config())
    value = out["__interrupt__"][0].value
    assert value["instructions"] == REVIEW_INSTRUCTIONS
    assert "yes/perfect" not in value["instructions"]
