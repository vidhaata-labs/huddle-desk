from typing import Literal

from dotenv import load_dotenv
from langchain.messages import AIMessage
from langgraph.graph import END

from .states import GenerateAnalystsState, InterviewState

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
