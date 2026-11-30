from typing import Literal

from dotenv import load_dotenv
from langgraph.graph import END

from .states import GenerateAnalystsState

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