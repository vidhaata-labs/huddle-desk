import logging
from typing import Literal

from langchain.messages import AIMessage, HumanMessage
from langgraph.graph import END
from langgraph.types import Send

from huddle_desk import decisions
from huddle_desk.config import get_settings
from huddle_desk.objects import Analyst
from huddle_desk.states import EXPERT_NAME, AnalystInterviewState, AnalystReviewState, ResearchPipelineState

logger = logging.getLogger(__name__)


def route_after_review(state: AnalystReviewState) -> Literal["generate_analysts", END]:
    """Regenerate the analysts when the human gave feedback; otherwise finish the review."""
    if state.get("human_feedback"):
        logger.info("route_after_review: regenerating analysts")
        return "generate_analysts"
    logger.info("route_after_review: finishing review")
    return END


def route_interview_turn(state: AnalystInterviewState) -> Literal["generate_question", "write_section"]:
    """Ask another question until the expert has answered max_turns times, then write the memo."""
    messages = state.get("messages")
    settings = get_settings()
    max_turns = state.get("max_turns", settings.max_turns)

    num_responses = len([msg for msg in messages if isinstance(msg, AIMessage) and msg.name == EXPERT_NAME])
    logger.info("route_interview_turn: expert_answers=%d max_turns=%d", num_responses, max_turns)
    if num_responses >= max_turns:
        return "write_section"
    if not settings.laya_early_stop:
        return "generate_question"

    analyst = state["analyst"]
    if isinstance(analyst, dict):
        analyst = Analyst(**analyst)
    decision = decisions.interview_done(analyst, messages)
    if decision.done:
        logger.info("route_interview_turn: ending early after %d answers (p=%.2f)", num_responses, decision.probability)
        return "write_section"
    return "generate_question"


def dispatch_interviews(state: ResearchPipelineState):
    """Fan out one interview per analyst with Send. Runs once the review subgraph has approved the panel."""
    analysts = state.get("analysts")
    topic = state.get("topic")
    logger.info("dispatch_interviews: interviews=%d", len(analysts))
    return [
        Send("run_interview", {
            "analyst": analyst.model_dump() if hasattr(analyst, "model_dump") else analyst,
            "messages": [HumanMessage(content=f"So you said you were writing an article on {topic}.")],
        })
        for analyst in analysts
    ]
