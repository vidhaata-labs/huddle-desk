from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from huddle_desk import nodes
from huddle_desk.graphs import report_writer, research_pipeline
from huddle_desk.objects import Analyst, AnalystPanel, SearchQuery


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


class FakePipelineModel:
    """Fake chat model for a whole run: a two-analyst panel, one search query, and fixed text for each writing step."""

    def __init__(self, schema=None):
        self._schema = schema

    def with_structured_output(self, schema):
        return FakePipelineModel(schema)

    def with_thinking_mode(self, enabled):
        return self

    def bind(self, **kwargs):
        return self

    def invoke(self, messages, **kwargs):
        schema = self._schema
        if schema is AnalystPanel:
            analysts = [
                Analyst(affiliation="A", name=f"Analyst {i}", role="R", description="D") for i in (1, 2)
            ]
            return AnalystPanel(analysts=analysts)
        if schema is SearchQuery:
            return SearchQuery(query="fake query")

        last = str(messages[-1].content)
        if last.startswith("Write the report introduction"):
            return AIMessage(content="INTRODUCTION TEXT")
        if last.startswith("Write the report conclusion"):
            return AIMessage(content="CONCLUSION TEXT")
        if last.startswith("Write a report based upon these memos"):
            return AIMessage(content="## Insights\nBODY TEXT\n\n## Sources\n- https://example.com")
        if last.startswith("Use this source"):
            return AIMessage(content="MEMO TEXT")
        return AIMessage(content="fake turn")


def test_research_pipeline_runs_the_review_and_the_report_writer_as_subgraphs():
    nodes_in_graph = set(research_pipeline.graph.get_graph().nodes)
    assert {"review_panel", "run_interview", "compose_report"} <= nodes_in_graph
    assert "generate_analysts" not in nodes_in_graph
    assert "review_analysts" not in nodes_in_graph
    assert "assemble_report" not in nodes_in_graph


def test_report_writer_graph_writes_the_parts_and_assembles_them():
    nodes_in_graph = set(report_writer.graph.get_graph().nodes)
    assert {"write_report", "write_introduction", "write_conclusion", "assemble_report"} <= nodes_in_graph


def test_review_feedback_loops_inside_the_subgraph_and_approval_reaches_interviews(monkeypatch, keyword_approval):
    fake = FakePanelModel()
    monkeypatch.setattr(nodes, "_chat_model", lambda: fake)
    # Stop before the interviews, so the test makes no search or model calls after approval.
    app = research_pipeline.builder.compile(checkpointer=MemorySaver(), interrupt_before=["run_interview"])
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


def test_full_run_writes_each_memo_once_and_assembles_the_report(monkeypatch, keyword_approval):
    fake = FakePipelineModel()
    monkeypatch.setattr(nodes, "_chat_model", lambda: fake)
    monkeypatch.setattr(nodes, "run_search", lambda query, settings: [{"url": "u", "content": "c"}])
    app = research_pipeline.builder.compile(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "full"}}

    app.invoke({"topic": "t", "max_analysts": 2}, config)
    out = app.invoke(Command(resume="yes"), config)

    # Two analysts, one memo each. The report subgraph must not add the memos a second time.
    assert out["memos"] == ["MEMO TEXT", "MEMO TEXT"]
    assert out["final_report"].startswith("INTRODUCTION TEXT\n\n---\n\n")
    assert "BODY TEXT" in out["final_report"]
    assert out["final_report"].endswith("CONCLUSION TEXT\n\n## Sources\n- https://example.com")


def test_report_writer_returns_only_the_final_report(monkeypatch):
    monkeypatch.setattr(nodes, "_chat_model", lambda: FakePipelineModel())
    out = report_writer.graph.invoke({"topic": "t", "memos": ["m1", "m2"]})
    assert set(out) == {"final_report"}
    assert out["final_report"].startswith("INTRODUCTION TEXT")
