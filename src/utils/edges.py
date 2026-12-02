from typing import Literal

from dotenv import load_dotenv
from langchain.messages import AIMessage, HumanMessage
from langgraph.graph import END
from langgraph.types import Send

from .states import GenerateAnalystsState, InterviewState, ResearchGraphState

# Conditional Edges

# Should Continue
def should_continue(state: GenerateAnalystsState) -> Literal["create_analysts", END]:
    """
    Return the next node to execute.
    """
    human_feedback = state.get("human_feedback", None)

    if human_feedback:
        return "create_analysts"

    return END

# Route Messages
def route_messages(state: InterviewState, name: str="expert") -> Literal["save_interview", "ask_question"]:
    """
    Route between question and answer.
    """

    # Get Messages
    messages = state.get("messages")
    max_turns = state.get("max_turns", 2)

    # Check the number of expert answers
    num_responses = len([msg for msg in messages if isinstance(msg, AIMessage) and msg.name == name])

    # If the number of expert answers is less than the max_turns, route to the expert
    if num_responses >= max_turns:
        return "save_interview"

    return "ask_question"

# Initiate All Interviews
def initiate_all_interviews(state: ResearchGraphState):
    """
    This is the map step where we run each interview in a sub-graph using Send API.
    """

    human_feedback = state.get("human_feedback")

    if human_feedback:
        # If there is human feedback, we need to regenerate the analysts and re-run the interviews
        return "create_analysts"
    else:
        # If there is no human feedback, we can proceed to run the interviews
        analysts = state.get("analysts")
        topic = state.get("topic")
        return [
            Send("conduct_interview", {
                "analyst": analyst.model_dump() if hasattr(analyst, "model_dump") else analyst,
                "messages": [
                    HumanMessage(content=f"So you said you were writing an article on {topic}."),
                ],
            }) for analyst in analysts
        ]
