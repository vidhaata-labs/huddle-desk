"""The only module that imports `laya`. Wraps Laya's typed decisions behind plain functions.

Two checkpoints from the same Laya repository are used, because they make different mistakes.
docs/superpowers/notes/2026-12-03-laya-probe.md has the measurements behind each question.
"""
import functools
import logging
import threading
from dataclasses import dataclass
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage

from huddle_desk.config import get_settings
from huddle_desk.states import EXPERT_NAME

logger = logging.getLogger(__name__)

SECOND_CHECKPOINT = "typed-decisions"  # subfolder of LAYA_MODEL
REVISE_FLOOR = 0.55  # the least the second checkpoint must give a change request; measured, see the notes
SIGN_OFF_CHARS = 400  # a sign-off is at the end of a message

APPROVAL_QUESTIONS = {
    "panel": {
        "type": "choice",
        "instructions": "Does the reviewer fully approve the panel of analysts?",
        "criteria": {
            "approve": "accepts the whole panel exactly as it is",
            "revise": "wants any change, even a small one after saying yes or ok",
            "unclear": "undecided, asks a question, says no without saying what to change, or makes no sense",
        },
    }
}

INTERVIEW_QUESTIONS = {
    "turn": {
        "type": "choice",
        "instructions": "What is the interviewer doing in this message?",
        "criteria": {
            "ending": "thanking the expert and finishing the interview",
            "asking": "asking the expert another question",
        },
    }
}


class LayaError(RuntimeError):
    """Laya could not load or could not make a prediction."""


@dataclass(frozen=True)
class ApprovalDecision:
    outcome: Literal["approve", "revise", "unsure"]
    confidence: float


@dataclass(frozen=True)
class InterviewDecision:
    done: bool
    probability: float


_load_lock = threading.Lock()


@functools.lru_cache(maxsize=None)
def _load(model: str, device: str, subfolder: str | None):
    import laya  # imported here so tests and graph imports never load torch

    return laya.load(model, device=None if device == "auto" else device, subfolder=subfolder)


def _run(call, subfolder: str | None = None):
    """Run `call(model)` on a Laya checkpoint, turning any failure into LayaError."""
    settings = get_settings()
    try:
        # Interviews run in parallel; lru_cache alone would let their first calls each load a copy.
        with _load_lock:
            model = _load(settings.laya_model, settings.laya_device, subfolder)
        return call(model)
    except Exception as exc:
        logger.exception("Laya failed")
        raise LayaError(f"Laya failed (LAYA_MODEL={settings.laya_model}): {exc}") from exc


def read_approval(reply: str) -> ApprovalDecision:
    """Read a reviewer's reply. Both checkpoints must support the outcome; otherwise it is unsure."""
    logger.debug("read_approval: reply=%r", reply)

    def ask(model):
        scores = model.predict({"reply": reply}, APPROVAL_QUESTIONS)["answers"]["panel"]["probabilities"]
        return {label: float(scores[label]) for label in ("approve", "revise", "unclear")}

    main = _run(ask)
    second = _run(ask, SECOND_CHECKPOINT)
    top = max(main, key=main.get)
    if top == "approve":
        confidence = min(main["approve"], second["approve"])
        agreed = max(second, key=second.get) == "approve"
    else:
        confidence = main[top]
        agreed = top == "revise" and second["revise"] >= REVISE_FLOOR
    outcome = top if agreed and confidence >= get_settings().laya_approval_min_confidence else "unsure"
    logger.info("read_approval: outcome=%s confidence=%.2f", outcome, confidence)
    return ApprovalDecision(outcome, confidence)


def interview_done(messages: list[BaseMessage]) -> InterviewDecision:
    """Whether the analyst's latest message signs off, which QUESTION_INSTRUCTIONS asks for once satisfied."""
    questions = [m for m in messages if isinstance(m, AIMessage) and m.name != EXPERT_NAME]
    if not questions:
        return InterviewDecision(False, 0.0)
    text = str(questions[-1].text)[-SIGN_OFF_CHARS:]
    logger.debug("interview_done: message=%r", text)

    def ask(model):
        answers = model.predict({"message": text}, INTERVIEW_QUESTIONS)["answers"]
        return float(answers["turn"]["probabilities"]["ending"])

    probability = _run(ask, SECOND_CHECKPOINT)
    done = probability >= get_settings().laya_early_stop_min_confidence
    logger.info("interview_done: done=%s probability=%.2f", done, probability)
    return InterviewDecision(done, probability)


def rate_sources(query: str, results: list[dict]) -> list[float]:
    """How likely each search result is to hold information about `query`, in input order."""
    if not results:
        return []
    states = [{"document": result["content"]} for result in results]
    logger.debug("rate_sources: query=%r documents=%r", query, states)
    # The query goes in the question: Laya separates results far better than with it in the state.
    questions = {"relevant": {"type": "noul", "instructions": f"This document contains information about: {query}"}}

    def ask(model):
        batch = model.predict_batch(states, questions)
        if len(batch) != len(states):
            raise ValueError(f"Laya returned {len(batch)} predictions for {len(states)} documents")
        return [float(item["answers"]["relevant"]["noul"]) for item in batch]

    scores = _run(ask)
    logger.info("rate_sources: count=%d min=%.2f max=%.2f", len(scores), min(scores), max(scores))
    return scores
