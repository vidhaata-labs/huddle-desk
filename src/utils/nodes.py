from dotenv import load_dotenv

from langchain.messages import HumanMessage, SystemMessage

from langgraph.types import interrupt

from .models import llm
from .objects import Perspectives
from .prompts import ANALYST_INSTRCUTIONS
from .states import GenerateAnalystsState

load_dotenv()

# Nodes
# Create analysts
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

# Human feedback
def human_feedback(state: GenerateAnalystsState):
    """
    This is where the human gives feedback about the analysts given.
    """

    # Interrupt the flow and ask the human for feedback
    feedback = interrupt({
        "question": "Are these analysts okay for you?",
        "analysts": [
            analyst.model_dump() if hasattr(analyst, "model_dump") else analyst for analyst in state.get("analysts", [])
        ],
        "instructions": "Return the feedback to regenerate the analysts "
        "or return empty/yes/perfect/continue/okay to approve and continue the graph."
    })

    # Validate the feedback and return it if valid, and return None otherwise
    if isinstance(feedback, str):
        feedback = feedback.strip()
        if feedback and feedback.lower() not in ["yes", "perfect", "continue", "okay"]:
            return {"human_feedback": feedback}

    return {"human_feedback": None}
        

