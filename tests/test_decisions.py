import logging
import sys
import threading
import time
import types

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from huddle_desk import decisions
from huddle_desk.config import get_settings
from huddle_desk.decisions import ApprovalDecision, InterviewDecision, LayaError

REAL_LOAD = decisions._load  # conftest replaces decisions._load for every test


def _panel(approve, revise=0.0):
    unclear = round(1 - approve - revise, 6)
    return {"type": "choice", "probabilities": {"approve": approve, "revise": revise, "unclear": unclear}}


def _turn(ending):
    return {"type": "choice", "probabilities": {"ending": ending, "asking": round(1 - ending, 6)}}


def _noul(p):
    return {"type": "noul", "noul": p}


class FakeModel:
    def __init__(self, answer=None, batch=None):
        self.answer = answer
        self.batch = batch or []
        self.predict_calls = []
        self.batch_calls = []

    def predict(self, state, questions):
        self.predict_calls.append((state, questions))
        return {"answers": {qid: self.answer for qid in questions}}

    def predict_batch(self, states, questions):
        self.batch_calls.append((states, questions))
        return [{"answers": {qid: a for qid in questions}} for a in self.batch]


def _use(monkeypatch, main=None, second=None):
    """Patch the loader: `main` is the base checkpoint, `second` is typed-decisions."""
    monkeypatch.setattr(decisions, "_load", lambda model, device, subfolder: second if subfolder else main)


def _approval(monkeypatch, main, second):
    _use(monkeypatch, FakeModel(main), FakeModel(second))
    return decisions.read_approval("some reply")


def test_approval_needs_both_checkpoints(monkeypatch):
    assert _approval(monkeypatch, _panel(0.95), _panel(0.8)) == ApprovalDecision("approve", 0.8)
    assert _approval(monkeypatch, _panel(0.95), _panel(0.69)).outcome == "unsure"
    assert _approval(monkeypatch, _panel(0.69), _panel(0.95)).outcome == "unsure"


def test_approval_at_threshold_is_decided(monkeypatch):
    assert _approval(monkeypatch, _panel(0.7), _panel(0.7)).outcome == "approve"


def test_revise_confidence_comes_from_the_base_checkpoint(monkeypatch):
    assert _approval(monkeypatch, _panel(0.1, 0.85), _panel(0.2, 0.55)) == ApprovalDecision("revise", 0.85)
    assert _approval(monkeypatch, _panel(0.2, 0.69), _panel(0.2, 0.6)).outcome == "unsure"


def test_revise_needs_support_from_the_second_checkpoint(monkeypatch):
    assert _approval(monkeypatch, _panel(0.1, 0.85), _panel(0.2, 0.54)).outcome == "unsure"


def test_unclear_reply_is_unsure(monkeypatch):
    assert _approval(monkeypatch, _panel(0.1, 0.1), _panel(0.1, 0.1)).outcome == "unsure"


def test_low_threshold_never_turns_a_change_request_into_an_approval(monkeypatch):
    monkeypatch.setenv("LAYA_APPROVAL_MIN_CONFIDENCE", "0.2")
    get_settings.cache_clear()
    assert _approval(monkeypatch, _panel(0.3, 0.6), _panel(0.3, 0.6)).outcome == "revise"
    assert _approval(monkeypatch, _panel(0.6, 0.1), _panel(0.3, 0.1)).outcome == "unsure"


def test_interview_done_reads_only_the_latest_analyst_message(monkeypatch):
    second = FakeModel(_turn(0.9))
    _use(monkeypatch, second=second)
    messages = [
        HumanMessage("topic"),
        AIMessage("First question?"),
        AIMessage("First answer.", name="expert"),
        AIMessage("Thank you so much for your time!"),
        AIMessage("You are welcome.", name="expert"),
    ]
    assert decisions.interview_done(messages) == InterviewDecision(True, 0.9)
    assert second.predict_calls[0][0] == {"message": "Thank you so much for your time!"}


def test_interview_done_sends_the_end_of_a_long_message(monkeypatch):
    second = FakeModel(_turn(0.9))
    _use(monkeypatch, second=second)
    decisions.interview_done([AIMessage("x" * 2000 + "Thank you!")])
    text = second.predict_calls[0][0]["message"]
    assert text.endswith("Thank you!") and len(text) == 400


def test_interview_done_threshold(monkeypatch):
    _use(monkeypatch, second=FakeModel(_turn(0.7)))
    assert decisions.interview_done([AIMessage("q")]).done is True
    _use(monkeypatch, second=FakeModel(_turn(0.69)))
    assert decisions.interview_done([AIMessage("q")]).done is False


def test_interview_without_an_analyst_message_is_not_done_and_skips_laya():
    # The conftest guard is active: loading Laya here would raise.
    messages = [HumanMessage("topic"), AIMessage("answer", name="expert")]
    assert decisions.interview_done(messages) == InterviewDecision(False, 0.0)


def test_rate_sources_scores_in_order_with_one_batch_call(monkeypatch):
    main = FakeModel(batch=[_noul(0.9), _noul(0.2), _noul(0.55)])
    _use(monkeypatch, main)
    results = [{"url": f"u{i}", "content": f"doc {i}"} for i in range(3)]
    assert decisions.rate_sources("battery cost", results) == [0.9, 0.2, 0.55]
    ((states, questions),) = main.batch_calls
    assert states == [{"document": f"doc {i}"} for i in range(3)]
    assert "battery cost" in questions["relevant"]["instructions"]


def test_rate_sources_empty_list_does_not_load_model():
    assert decisions.rate_sources("q", []) == []


def test_rate_sources_batch_length_mismatch_raises_laya_error(monkeypatch):
    _use(monkeypatch, FakeModel(batch=[_noul(0.9), _noul(0.2)]))
    results = [{"url": f"u{i}", "content": f"doc {i}"} for i in range(3)]
    with pytest.raises(LayaError, match="2 predictions for 3 documents"):
        decisions.rate_sources("q", results)


def test_malformed_result_raises_laya_error_not_key_error(monkeypatch):
    _use(monkeypatch, FakeModel({}), FakeModel({}))
    with pytest.raises(LayaError):
        decisions.read_approval("ok")


def test_load_failure_raises_laya_error_naming_the_model(monkeypatch):
    def boom(*args):
        raise OSError("no network")

    monkeypatch.setattr(decisions, "_load", boom)
    with pytest.raises(LayaError, match=r"LAYA_MODEL=convaiinnovations/laya.*no network"):
        decisions.read_approval("ok")


def test_parallel_first_calls_load_each_checkpoint_once(monkeypatch):
    # Interviews run in parallel threads, so their first Laya calls can overlap.
    loads = []

    def slow_load(model, **kwargs):
        loads.append((model, kwargs))
        time.sleep(0.05)
        return FakeModel(_turn(0.1))

    monkeypatch.setitem(sys.modules, "laya", types.SimpleNamespace(load=slow_load))
    monkeypatch.setattr(decisions, "_load", REAL_LOAD)
    REAL_LOAD.cache_clear()
    try:
        threads = [threading.Thread(target=decisions.interview_done, args=([AIMessage("q")],)) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        REAL_LOAD.cache_clear()
    assert loads == [("convaiinnovations/laya", {"device": None, "subfolder": "typed-decisions"})]


def test_text_given_to_laya_is_logged_only_at_debug(monkeypatch, caplog):
    def run_all():
        decisions.read_approval("needle-reply")
        decisions.interview_done([AIMessage("needle-message")])
        decisions.rate_sources("q", [{"url": "u", "content": "needle-document"}])

    main = FakeModel(_panel(0.9), batch=[_noul(0.5)])

    class Second(FakeModel):
        def predict(self, state, questions):
            self.answer = _turn(0.1) if "message" in state else _panel(0.9)
            return super().predict(state, questions)

    _use(monkeypatch, main, Second())
    with caplog.at_level(logging.INFO, logger="huddle_desk"):
        run_all()
    assert "needle" not in caplog.text
    with caplog.at_level(logging.DEBUG, logger="huddle_desk"):
        run_all()
    for needle in ("needle-reply", "needle-message", "needle-document"):
        assert needle in caplog.text
