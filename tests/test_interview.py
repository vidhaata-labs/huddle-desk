from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from huddle_desk import nodes, routing
from huddle_desk.config import get_settings
from huddle_desk.graphs.analyst_interview import graph as interview_graph
from huddle_desk.objects import SearchQuery
from huddle_desk.states import ResearchPipelineState


def test_route_stops_after_max_turns():
    expert = AIMessage(content="a", name="expert")
    state_one = {"messages": [HumanMessage(content="q"), expert], "max_turns": 2}
    assert routing.route_interview_turn(state_one) == "generate_question"
    state_two = {"messages": [expert, expert], "max_turns": 2}
    assert routing.route_interview_turn(state_two) == "write_section"


def test_route_uses_env_default_when_state_omits_max_turns(monkeypatch):
    monkeypatch.setenv("MAX_TURNS", "1")
    get_settings.cache_clear()
    state = {"messages": [AIMessage(content="a", name="expert")]}
    assert routing.route_interview_turn(state) == "write_section"
    get_settings.cache_clear()


class FakeStructured:
    def invoke(self, messages):
        return SearchQuery(query="fake query")


class FakeChat:
    def with_structured_output(self, schema):
        return FakeStructured()

    def invoke(self, messages, **kwargs):
        return AIMessage(content="fake answer")

    def with_thinking_mode(self, enabled):
        return self

    def bind(self, **kwargs):
        return self


def test_interview_graph_nodes_are_the_approved_set():
    nodes_in_graph = set(interview_graph.get_graph().nodes)
    assert {"generate_question", "search_web", "generate_answer", "write_section"} <= nodes_in_graph
    assert "save_interview" not in nodes_in_graph


def test_bug_memos_reach_the_parent_graph(monkeypatch):
    monkeypatch.setattr(nodes, "_chat_model", lambda: FakeChat())
    monkeypatch.setattr(nodes, "run_search", lambda query, settings: [{"url": "u", "content": "c"}])

    analyst = {"affiliation": "X", "name": "A", "role": "R", "description": "D"}

    def fan_out(state: ResearchPipelineState):
        # Same shape as routing.dispatch_interviews: one Send per analyst.
        return [Send("run_interview", {
            "analyst": analyst,
            "messages": [HumanMessage(content="So you said you were writing an article on t.")],
        })]

    builder = StateGraph(ResearchPipelineState)
    builder.add_node("run_interview", interview_graph)
    builder.add_conditional_edges(START, fan_out, ["run_interview"])
    builder.add_edge("run_interview", END)
    parent = builder.compile()

    out = parent.invoke({"topic": "t", "max_analysts": 1})
    assert len(out["memos"]) == 1
