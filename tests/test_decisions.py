import logging

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from huddle_desk import decisions
from huddle_desk.config import get_settings
from huddle_desk.decisions import ApprovalDecision, InterviewDecision, LayaError
from huddle_desk.objects import Analyst


def _choice(label, p, abstain=False, route="auto"):
    other = "revise" if label == "approve" else "approve"
    return {"type": "choice", "choice": label, "probabilities": {label: p, other: round(1 - p, 6)},
            "answer_confidence": p, "abstain": abstain, "route": route}


def _noul(p, abstain=False, route="auto"):
    return {"type": "noul", "noul": p, "probabilities": {"false": round(1 - p, 6), "true": p},
            "answer_confidence": max(p, 1 - p), "abstain": abstain, "route": route}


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


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setenv("LAYA_APPROVAL_MIN_CONFIDENCE", "0.7")
    monkeypatch.setenv("LAYA_EARLY_STOP_MIN_CONFIDENCE", "0.7")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _use(monkeypatch, fake):
    monkeypatch.setattr(decisions, "_load", lambda device: fake)
    return fake


ANALYST = Analyst(affiliation="Acme", name="Dana Reyes", role="Economist", description="Cares about costs.")


def test_read_approval_returns_top_label_above_threshold(monkeypatch):
    _use(monkeypatch, FakeModel(_choice("approve", 0.9)))
    assert decisions.read_approval("looks good") == ApprovalDecision("approve", 0.9)
    _use(monkeypatch, FakeModel(_choice("revise", 0.8)))
    assert decisions.read_approval("add a regulator").outcome == "revise"


def test_read_approval_at_threshold_is_decided(monkeypatch):
    _use(monkeypatch, FakeModel(_choice("approve", 0.7)))
    assert decisions.read_approval("ok").outcome == "approve"


def test_read_approval_below_threshold_is_unsure(monkeypatch):
    _use(monkeypatch, FakeModel(_choice("approve", 0.69)))
    assert decisions.read_approval("ok").outcome == "unsure"


def test_read_approval_abstain_or_review_is_unsure(monkeypatch):
    _use(monkeypatch, FakeModel(_choice("approve", 0.95, abstain=True)))
    assert decisions.read_approval("ok").outcome == "unsure"
    _use(monkeypatch, FakeModel(_choice("approve", 0.95, route="review")))
    assert decisions.read_approval("ok").outcome == "unsure"


def test_read_approval_uses_approve_and_revise_labels(monkeypatch):
    fake = _use(monkeypatch, FakeModel(_choice("approve", 0.9)))
    decisions.read_approval("ok")
    state, questions = fake.predict_calls[0]
    assert state == {"reply": "ok"}
    (question,) = questions.values()
    assert question["type"] == "choice"
    assert set(question["criteria"]) == {"approve", "revise"}


def test_interview_done_true_at_threshold(monkeypatch):
    _use(monkeypatch, FakeModel(_noul(0.7)))
    assert decisions.interview_done(ANALYST, [HumanMessage("hi")]) == InterviewDecision(True, 0.7)
    _use(monkeypatch, FakeModel(_noul(0.69)))
    assert decisions.interview_done(ANALYST, [HumanMessage("hi")]).done is False


def test_interview_done_false_when_abstaining(monkeypatch):
    _use(monkeypatch, FakeModel(_noul(0.99, abstain=True)))
    assert decisions.interview_done(ANALYST, [HumanMessage("hi")]).done is False


def test_interview_done_accepts_messages_and_persona(monkeypatch):
    fake = _use(monkeypatch, FakeModel(_noul(0.8)))
    messages = [AIMessage("What drives costs?", name="Dana Reyes"), HumanMessage("Mostly energy prices.")]
    decisions.interview_done(ANALYST, messages)
    state, _ = fake.predict_calls[0]
    text = str(state)
    assert "Dana Reyes" in text
    assert "Mostly energy prices." in text


def test_rate_sources_scores_in_order_with_one_batch_call(monkeypatch):
    fake = _use(monkeypatch, FakeModel(batch=[_noul(0.9), _noul(0.2, abstain=True), _noul(0.55)]))
    results = [{"url": f"u{i}", "content": f"doc {i}"} for i in range(3)]
    assert decisions.rate_sources("q?", results) == [0.9, 0.2, 0.55]
    assert len(fake.batch_calls) == 1
    states, _ = fake.batch_calls[0]
    assert states == [{"question": "q?", "document": f"doc {i}"} for i in range(3)]


def test_rate_sources_empty_list_does_not_load_model():
    assert decisions.rate_sources("q", []) == []


def test_rate_sources_batch_length_mismatch_raises_laya_error(monkeypatch):
    _use(monkeypatch, FakeModel(batch=[_noul(0.9), _noul(0.2)]))
    results = [{"url": f"u{i}", "content": f"doc {i}"} for i in range(3)]
    with pytest.raises(LayaError, match="2.*3|3.*2"):
        decisions.rate_sources("q?", results)


def test_malformed_result_raises_laya_error_not_key_error(monkeypatch):
    class NoApproval:
        def predict(self, state, questions):
            return {"answers": {}}

    _use(monkeypatch, NoApproval())
    with pytest.raises(LayaError):
        decisions.read_approval("ok")


def test_load_failure_raises_laya_error_naming_engine(monkeypatch):
    def boom(device):
        raise OSError("no network")

    monkeypatch.setattr(decisions, "_load", boom)
    with pytest.raises(LayaError, match=r"Laya failed \(vega engine, device=auto\): no network"):
        decisions.read_approval("ok")


def test_prediction_failure_raises_laya_error(monkeypatch):
    class Broken:
        def predict(self, state, questions):
            raise ValueError("bad state")

    _use(monkeypatch, Broken())
    with pytest.raises(LayaError, match="bad state"):
        decisions.read_approval("ok")


def test_reply_text_is_not_logged_at_info(monkeypatch, caplog):
    _use(monkeypatch, FakeModel(_choice("approve", 0.9)))
    with caplog.at_level(logging.INFO, logger="huddle_desk"):
        decisions.read_approval("needle-reply")
    assert "needle-reply" not in caplog.text
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="huddle_desk"):
        decisions.read_approval("needle-reply")
    assert "needle-reply" in caplog.text
