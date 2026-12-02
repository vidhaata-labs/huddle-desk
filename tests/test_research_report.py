from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from huddle_desk import nodes
from huddle_desk.graphs import research_report
from huddle_desk.objects import Analyst, AnalystPanel


class FakePanelModel:
    """Fake chat model: each panel it writes is named after the call number."""

    def __init__(self):
        self.calls = 0

    def with_structured_output(self, schema):
        return self

    def invoke(self, messages):
        self.calls += 1
        analyst = Analyst(affiliation="A", name=f"Analyst {self.calls}", role="R", description="D")
        return AnalystPanel(analysts=[analyst])


def test_research_report_runs_the_review_as_a_subgraph():
    nodes_in_graph = set(research_report.graph.get_graph().nodes)
    assert "review_panel" in nodes_in_graph
    assert "generate_analysts" not in nodes_in_graph
    assert "review_analysts" not in nodes_in_graph


def test_review_feedback_loops_inside_the_subgraph_and_approval_reaches_interviews(monkeypatch):
    fake = FakePanelModel()
    monkeypatch.setattr(nodes, "_chat_model", lambda: fake)
    # Stop before the interviews, so the test makes no search or model calls after approval.
    app = research_report.builder.compile(checkpointer=MemorySaver(), interrupt_before=["run_interview"])
    config = {"configurable": {"thread_id": "review"}}

    first = app.invoke({"topic": "t", "max_analysts": 1}, config)
    assert "__interrupt__" in first  # the first panel is paused for review
    assert fake.calls == 1

    second = app.invoke(Command(resume="make them more junior"), config)
    assert "__interrupt__" in second  # the revised panel is paused again
    assert fake.calls == 2

    app.invoke(Command(resume="yes"), config)
    assert app.get_state(config).next == ("run_interview",)
    assert fake.calls == 2
