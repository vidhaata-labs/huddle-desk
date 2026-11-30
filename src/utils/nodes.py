from dotenv import load_dotenv

from langchain.messages import HumanMessage, SystemMessage
from langchain_core.messages import get_buffer_string
from langgraph.types import interrupt

from crw import CrwClient
from langchain_tavily import TavilySearch

from .models import llm
from .objects import Analyst, Perspectives, SearchQuery
from .prompts import ANALYST_INSTRUCTIONS, QUESTION_INSTRUCTIONS, SEARCH_INSTRUCTIONS, ANSWER_INSTRUCTIONS, SECTION_WRITER_INSTRUCTIONS
from .states import GenerateAnalystsState, InterviewState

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

    # Create a System Message for Analysts instructions
    system_message = ANALYST_INSTRUCTIONS.format(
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
        
# Generate questions
def generate_questions(state: InterviewState):
    """
    Generate the questions.
    """

    # Get analyst from the state
    analyst = state["analyst"]

    if isinstance(analyst, dict):
        analyst = Analyst.model_validate(analyst)

    # Create a system message for question instructions
    system_message = QUESTION_INSTRUCTIONS.format(
        goals=analyst.persona,
    )

    # Get messages from the state
    messages = state["messages"]

    # Generate question
    question = llm.invoke([SystemMessage(content=system_message)] + messages)

    return {"messages": [question]}

# Search Web with Tavily
def search_web_1(state: InterviewState):
    """
    Retrieve docs from the web.
    """

    # Search query
    structured_llm = llm.with_structured_output(SearchQuery)
    search_query = structured_llm.invoke([SystemMessage(content=SEARCH_INSTRUCTIONS) + state["messages"]])

    # Initialize Tavily Search
    tavily_search = TavilySearch(max_results=3)
    
    # Search the web
    data = tavily_search.invoke(query=search_query.query)

    # Get the search results
    search_results = data.get("results", data)

    # Format the search results
    formatted_results = "\n\n---\n\n".join(
        [
            f'<Document href="{result["url"]}"/>\n{result["content"]}\n</Document>'
            for result in search_results
        ]
    )

    return {"context": [formatted_results]}

# Search Web with fastCRW
def search_web_2(state: InterviewState):
    """
    Retrieve docs from the web.
    """

    # Search query
    structured_llm = llm.with_structured_output(SearchQuery)
    search_query = structured_llm.invoke([SystemMessage(content=SEARCH_INSTRUCTIONS) + state["messages"]])

    # Initialize fastCRW Search
    crw_search = CrwClient()

    # Search the web
    data = crw_search.search(search_query.query, limit=3)

    # Get the search results
    search_results = data.get("results", data) if isinstance(data, dict) else data

    # Format the search results
    formatted_results = "\n\n---\n\n".join(
        [
            f'<Document href="{result["url"]}"/>\n{result["content"]}\n</Document>'
            for result in search_results
        ]
    )

    return {"context": [formatted_results]}

# Generate answer
def generate_answer(state: InterviewState):
    """
    Generate the answer to a question.
    """

    # Get the data from the state
    analyst = state["analyst"]
    messages = state["messages"]
    context = state["context"]

    if isinstance(analyst, dict):
        analyst = Analyst.model_validate(analyst)

    # Create a system message for answer instructions
    system_message = ANSWER_INSTRUCTIONS.format(
        goals=analyst.persona,
        context=context
    )

    # Generate answer
    answer = llm.invoke([SystemMessage(content=system_message)] + messages)

    # Name the message as if it is comming from an expert
    answer.name = "expert"

    # Append the answer to the state
    return {"messages": [answer]}

# Save Interview
def save_interview(state: InterviewState):
    """
    Save the interview.
    """
    
    # Get the data from the state
    messages = state["messages"]

    # Convert the messages to a string
    interview = get_buffer_string(messages)

    return {"interview": interview}


# Write Section
def write_section(state: InterviewState):
    """
    Write a section of the report.
    """

    # Get the data from the state
    context = state["context"]
    analyst = state["analyst"]

    if isinstance(analyst, dict):
        analyst = Analyst.model_validate(analyst)

    # Create a system message for section writer instructions
    system_message = SECTION_WRITER_INSTRUCTIONS.format(
        focus=analyst.description
    )

    # Generate section
    section = llm.invoke([SystemMessage(content=system_message)] + 
                         [HumanMessage(content=f"Use this source to write your section: {context}")])

    return {"section": [section.content]}


