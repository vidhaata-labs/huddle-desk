from dotenv import load_dotenv

from langchain.messages import HumanMessage, SystemMessage

from .models import llm
from .objects import Perspectives
from .prompts import ANALYST_INSTRCUTIONS
from .states import GenerateAnalystsState

load_dotenv()

# Nodes
def create_analysts(state: GenerateAnalystsState):
    """
    Create analysts.
    """

    # Fetch the details from the state
    topic = state["topic"]
    max_analysts = state["max_analysts"]
    human_feedback = state.get("human_feedback", "")

    # Enforce structured output from the llm
    structured_llm = llm.with_structured_output(Perspectives)

    # Create a System Message
    system_message = ANALYST_INSTRCUTIONS.format(
        topic=topic,
        human_feedback=human_feedback,
        max_analysts=max_analysts,
    )

    # Generate analysts
    perspectives = structured_llm.invoke(
        [
            SystemMessage(content=system_message),
            HumanMessage(content="Generate the set of analysts."),
        ]
    )
    return {"analysts": perspectives.analysts}