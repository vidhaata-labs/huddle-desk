"""The only module that imports `laya`. Wraps Laya's typed decisions behind plain functions."""
import functools
import logging
from dataclasses import dataclass
from typing import Literal

from langchain_core.messages import BaseMessage

from huddle_desk.config import get_settings
from huddle_desk.objects import Analyst

logger = logging.getLogger(__name__)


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


APPROVAL_QUESTIONS = {
    "approval": {
        "type": "choice",
        "instructions": (
            "A reviewer was shown a proposed panel of analysts and typed a short reply. "
            "Decide whether the reply is agreement (approve, yes, ok, looks good, go ahead) "
            "or a request to change the panel."
        ),
        "criteria": {
            "approve": (
                "agreement: the reviewer accepts the panel as it is and wants to continue; "
                "the reply says yes, ok, approve, looks good or go ahead"
            ),
            "revise": "change request: the reviewer wants analysts added, removed or changed",
        },
    }
}

INTERVIEW_QUESTIONS = {
    "enough": {
        "type": "noul",
        "instructions": (
            "The analyst has gathered specific, non-obvious insights that cover their goals, "
            "and needs no further questions."
        ),
    }
}

SOURCE_QUESTIONS = {
    "relevant": {
        "type": "noul",
        "instructions": "This document contains information that helps answer the question.",
    }
}


@functools.lru_cache(maxsize=1)
def _load(device: str):
    import laya  # imported here so tests and non-Laya runs never load torch

    if device == "auto":
        return laya.load(vegaml=True)
    return laya.load(vegaml=True, device=device)


def _run(call):
    """Load the model and run `call(model)`, turning any failure into LayaError."""
    device = get_settings().laya_device
    try:
        return call(_load(device))
    except Exception as exc:
        logger.exception("Laya failed")
        raise LayaError(f"Laya failed (vega engine, device={device}): {exc}") from exc


def read_approval(reply: str) -> ApprovalDecision:
    settings = get_settings()
    logger.debug("read_approval: reply=%r", reply)
    def parse(m):
        answer = m.predict({"reply": reply}, APPROVAL_QUESTIONS)["answers"]["approval"]
        label = answer["choice"]
        return label, float(answer["probabilities"][label]), answer.get("route"), bool(answer.get("abstain"))

    label, probability, route, abstain = _run(parse)
    logger.debug("read_approval: label=%s abstain=%s route=%s", label, abstain, route)
    if abstain or route == "review" or probability < settings.laya_approval_min_confidence:
        outcome = "unsure"
    else:
        outcome = label
    logger.info("read_approval: outcome=%s confidence=%.2f", outcome, probability)
    return ApprovalDecision(outcome, probability)


def _line(message: BaseMessage) -> str:
    speaker = getattr(message, "name", None) or message.type
    return f"{speaker}: {message.content}"


def interview_done(analyst: Analyst, messages: list[BaseMessage]) -> InterviewDecision:
    settings = get_settings()
    transcript = "\n".join(_line(m) for m in messages)
    state = {"analyst": analyst.persona, "interview": transcript}
    logger.debug("interview_done: state=%r", state)
    def parse(m):
        answer = m.predict(state, INTERVIEW_QUESTIONS)["answers"]["enough"]
        return float(answer["noul"]), bool(answer.get("abstain"))

    probability, abstain = _run(parse)
    done = (not abstain) and probability >= settings.laya_early_stop_min_confidence
    logger.info("interview_done: done=%s probability=%.2f abstain=%s", done, probability, abstain)
    return InterviewDecision(done, probability)


def rate_sources(question: str, results: list[dict]) -> list[float]:
    if not results:
        return []
    states = [{"question": question, "document": r["content"]} for r in results]
    logger.debug("rate_sources: question=%r documents=%d", question, len(states))

    def parse(m):
        batch = m.predict_batch(states, SOURCE_QUESTIONS)
        if len(batch) != len(results):
            raise ValueError(f"Laya returned {len(batch)} predictions for {len(results)} documents")
        out = []
        for item in batch:
            answer = item["answers"]["relevant"]
            logger.debug("rate_sources: abstain=%s route=%s", answer.get("abstain"), answer.get("route"))
            out.append(float(answer["noul"]))
        return out

    scores = _run(parse)
    logger.info("rate_sources: count=%d min=%.2f max=%.2f", len(scores), min(scores), max(scores))
    return scores
