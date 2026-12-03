import logging
from typing import Literal

from langchain.messages import AIMessage, HumanMessage
from langgraph.graph import END
from langgraph.types import Send

from huddle_desk import decisions
from huddle_desk.config import get_settings
from huddle_desk.states import EXPERT_NAME, AnalystInterviewState, AnalystReviewState, ResearchPipelineState

logger = logging.getLogger(__name__)


def route_after_review(state: AnalystReviewState) -> Literal["generate_analysts", END]:
    """Regenerate the analysts when the human gave feedback; otherwise finish the review."""
    if state.get("human_feedback"):
        logger.info("route_after_review: regenerating analysts")
        return "generate_analysts"
    logger.info("route_after_review: finishing review")
    return END


def route_after_question(state: AnalystInterviewState) -> Literal["search_web", "write_section"]:
    """With LAYA_EARLY_STOP on, write the memo once the analyst signs off instead of searching for a goodbye."""
    messages = state["messages"]
    answers = sum(isinstance(msg, AIMessage) and msg.name == EXPERT_NAME for msg in messages)
    if answers and get_settings().laya_early_stop and decisions.interview_done(messages).done:
        logger.info("route_after_question: analyst signed off after %d answers", answers)
        return "write_section"
    return "search_web"


def route_interview_turn(state: AnalystInterviewState) -> Literal["generate_question", "write_section"]:
    """Ask another question until the expert has answered max_turns times, then write the memo."""
    messages = state.get("messages")
    max_turns = state.get("max_turns", get_settings().max_turns)

    num_responses = len([msg for msg in messages if isinstance(msg, AIMessage) and msg.name == EXPERT_NAME])
    logger.info("route_interview_turn: expert_answers=%d max_turns=%d", num_responses, max_turns)
    if num_responses >= max_turns:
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
