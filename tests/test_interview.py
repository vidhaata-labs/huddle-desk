import pytest
import requests
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from huddle_desk import decisions, nodes, routing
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


def _raise(*args, **kwargs):
    raise AssertionError("Laya must not be called")


def _set_early_stop(monkeypatch, value):
    monkeypatch.setenv("LAYA_EARLY_STOP", value)
    get_settings.cache_clear()


def _after_question(answers):
    turns = [AIMessage(content="q"), AIMessage(content="a", name="expert")] * answers
    return {"messages": [HumanMessage(content="topic"), *turns, AIMessage(content="latest question")]}


def test_early_stop_off_never_calls_laya(monkeypatch):
    monkeypatch.setattr(decisions, "interview_done", _raise)
    assert routing.route_after_question(_after_question(1)) == "search_web"


def test_early_stop_needs_an_expert_answer_first(monkeypatch):
    _set_early_stop(monkeypatch, "true")
    monkeypatch.setattr(decisions, "interview_done", _raise)
    assert routing.route_after_question(_after_question(0)) == "search_web"


def test_early_stop_follows_laya(monkeypatch):
    _set_early_stop(monkeypatch, "true")
    monkeypatch.setattr(decisions, "interview_done", lambda m: decisions.InterviewDecision(True, 0.9))
    assert routing.route_after_question(_after_question(1)) == "write_section"
    monkeypatch.setattr(decisions, "interview_done", lambda m: decisions.InterviewDecision(False, 0.3))
    assert routing.route_after_question(_after_question(1)) == "search_web"


def test_sign_off_ends_the_interview_without_another_search(monkeypatch):
    _set_early_stop(monkeypatch, "true")
    searches = []
    monkeypatch.setattr(nodes, "_chat_model", lambda: FakeChat())
    monkeypatch.setattr(nodes, "run_search", lambda query, settings: searches.append(query) or [])
    monkeypatch.setattr(decisions, "interview_done", lambda m: decisions.InterviewDecision(True, 0.9))
    analyst = {"affiliation": "X", "name": "A", "role": "R", "description": "D"}
    out = interview_graph.invoke({"analyst": analyst, "messages": [HumanMessage("topic")], "max_turns": 5})
    assert len(searches) == 1
    assert len(out["memos"]) == 1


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


INTERVIEW = {
    "analyst": {"affiliation": "X", "name": "A", "role": "R", "description": "D"},
    "search_results": [],
    "messages": [
        HumanMessage("topic"),
        AIMessage("question 1"),
        AIMessage("answer 1", name="expert"),
        AIMessage("question 2"),
    ],
}


def _messages_sent(monkeypatch, node, state):
    sent = []

    class Chat(FakeChat):
        def invoke(self, messages, **kwargs):
            sent.extend((m.type, m.content) for m in messages[1:])
            return AIMessage(content="reply")

    monkeypatch.setattr(nodes, "_chat_model", lambda: Chat())
    node(state)
    return sent


def test_analyst_sees_the_expert_as_the_other_speaker(monkeypatch):
    state = {**INTERVIEW, "messages": INTERVIEW["messages"][:3]}
    assert _messages_sent(monkeypatch, nodes.generate_question, state) == [
        ("human", "topic"), ("ai", "question 1"), ("human", "answer 1"),
    ]


def test_expert_sees_the_analyst_as_the_other_speaker(monkeypatch):
    assert _messages_sent(monkeypatch, nodes.generate_answer, INTERVIEW) == [
        ("human", "topic"), ("human", "question 1"), ("ai", "answer 1"), ("human", "question 2"),
    ]


RESULTS = [{"url": "a", "content": "A"}, {"url": "b", "content": "B"}, {"url": "c", "content": "C"}]


def _filter_settings(monkeypatch, on):
    monkeypatch.setenv("LAYA_SOURCE_FILTER", "true" if on else "false")
    monkeypatch.setenv("LAYA_SOURCE_MIN_RELEVANCE", "0.5")
    get_settings.cache_clear()
    return get_settings()


def _urls(results):
    return [r["url"] for r in results]


def test_filter_off_keeps_all_and_never_calls_laya(monkeypatch):
    settings = _filter_settings(monkeypatch, False)
    monkeypatch.setattr(decisions, "rate_sources", _raise)
    assert nodes._filter_sources("q", RESULTS, settings) == RESULTS


def test_filter_drops_below_threshold_and_keeps_order(monkeypatch):
    settings = _filter_settings(monkeypatch, True)
    monkeypatch.setattr(decisions, "rate_sources", lambda q, r: [0.9, 0.2, 0.5])
    assert _urls(nodes._filter_sources("q", RESULTS, settings)) == ["a", "c"]


def test_filter_keeps_best_when_all_below(monkeypatch):
    settings = _filter_settings(monkeypatch, True)
    monkeypatch.setattr(decisions, "rate_sources", lambda q, r: [0.1, 0.4, 0.3])
    assert _urls(nodes._filter_sources("q", RESULTS, settings)) == ["b"]


def test_filter_empty_results_returns_empty_without_laya(monkeypatch):
    settings = _filter_settings(monkeypatch, True)
    monkeypatch.setattr(decisions, "rate_sources", _raise)
    assert nodes._filter_sources("q", [], settings) == []


def test_search_web_filters_by_the_search_query(monkeypatch):
    _filter_settings(monkeypatch, True)
    seen = []

    def fake_rate(query, results):
        seen.append(query)
        return [0.9, 0.1, 0.8]

    monkeypatch.setattr(nodes, "_chat_model", lambda: FakeChat())
    monkeypatch.setattr(nodes, "run_search", lambda query, settings: list(RESULTS))
    monkeypatch.setattr(decisions, "rate_sources", fake_rate)
    out = nodes.search_web({"messages": [HumanMessage("intro"), AIMessage("What drives cost?")]})
    assert seen == ["fake query"]
    text = out["search_results"][0]
    assert 'href="a"' in text and 'href="c"' in text
    assert 'href="b"' not in text


class FlakyChat(FakeChat):
    """Fails the first `failures` calls with `error`, then answers normally."""

    def __init__(self, error, failures):
        self.error = error
        self.failures = failures
        self.calls = 0

    def invoke(self, messages, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error
        return super().invoke(messages, **kwargs)


def _run_interview(monkeypatch, chat):
    monkeypatch.setattr(nodes, "_chat_model", lambda: chat)
    monkeypatch.setattr(nodes, "run_search", lambda query, settings: [{"url": "u", "content": "c"}])
    analyst = {"affiliation": "X", "name": "A", "role": "R", "description": "D"}
    return interview_graph.invoke({"analyst": analyst, "messages": [HumanMessage("topic")], "max_turns": 1})


def test_interview_survives_a_model_timeout(monkeypatch):
    out = _run_interview(monkeypatch, FlakyChat(requests.ReadTimeout("slow"), failures=1))
    assert len(out["memos"]) == 1


def test_interview_stops_after_three_timeouts(monkeypatch):
    chat = FlakyChat(requests.ReadTimeout("slow"), failures=99)
    with pytest.raises(requests.ReadTimeout):
        _run_interview(monkeypatch, chat)
    assert chat.calls == 3


def test_other_errors_are_not_retried(monkeypatch):
    chat = FlakyChat(ValueError("bad request"), failures=99)
    with pytest.raises(ValueError):
        _run_interview(monkeypatch, chat)
    assert chat.calls == 1
