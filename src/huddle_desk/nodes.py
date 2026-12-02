from langchain.messages import HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import get_buffer_string
from langgraph.types import interrupt

from huddle_desk.config import get_settings
from huddle_desk.llm import get_llm
from huddle_desk.objects import Analyst, AnalystPanel, SearchQuery
from huddle_desk.prompts import (
    ANALYST_INSTRUCTIONS,
    ANSWER_INSTRUCTIONS,
    INTRO_CONCLUSION_INSTRUCTIONS,
    QUESTION_INSTRUCTIONS,
    REPORT_WRITER_INSTRUCTIONS,
    SECTION_WRITER_INSTRUCTIONS,
    SEARCH_INSTRUCTIONS,
)
from huddle_desk.search import format_documents
from huddle_desk.states import AnalystInterviewState, AnalystReviewState, ResearchReportState
from huddle_desk.tools import crw_search, tavily_search


def _chat_model() -> BaseChatModel:
    """The chat model for the provider configured in LLM_PROVIDER."""
    return get_llm(get_settings())


# Nodes
# Generate analysts
def generate_analysts(state: AnalystReviewState):
    """
    Generate the analyst panel.
    """

    # Fetch the details from the state
    topic = state["topic"]
    max_analysts = state["max_analysts"]
    human_feedback = state.get("human_feedback", "")

    # Enforce structured output from the llm
    structured_llm = _chat_model().with_structured_output(AnalystPanel)

    # Create a System Message for Analysts instructions
    system_message = ANALYST_INSTRUCTIONS.format(
        topic=topic,
        human_feedback=human_feedback,
        max_analysts=max_analysts,
    )

    # Generate analysts
    panel = structured_llm.invoke(
        [
            SystemMessage(content=system_message),
            HumanMessage(content="Generate the set of analysts."),
        ]
    )
    return {"analysts": panel.analysts}


# Review analysts
def review_analysts(state: AnalystReviewState):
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


# Generate question
def generate_question(state: AnalystInterviewState):
    """
    Generate the next interview question.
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
    question = _chat_model().invoke([SystemMessage(content=system_message)] + messages)

    return {"messages": [question]}


# Search web with Tavily
def search_web_1(state: AnalystInterviewState):
    """
    Retrieve docs from the web with Tavily.
    """

    # Search query
    search_query = _chat_model().with_structured_output(SearchQuery).invoke(
        [SystemMessage(content=SEARCH_INSTRUCTIONS), *state["messages"]]
    )

    results = tavily_search.invoke({"query": search_query.query, "max_results": get_settings().search_max_results})

    return {"context": [format_documents(results)]}


# Search web with fastCRW
def search_web_2(state: AnalystInterviewState):
    """
    Retrieve docs from the web with fastCRW.
    """

    # Search query
    search_query = _chat_model().with_structured_output(SearchQuery).invoke(
        [SystemMessage(content=SEARCH_INSTRUCTIONS), *state["messages"]]
    )

    results = crw_search.invoke({"query": search_query.query, "max_results": get_settings().search_max_results})

    return {"context": [format_documents(results)]}


# Generate answer
def generate_answer(state: AnalystInterviewState):
    """
    Generate the expert's answer to a question.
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
    answer = _chat_model().invoke([SystemMessage(content=system_message)] + messages)

    # Name the message as if it is comming from an expert
    answer.name = "expert"

    # Append the answer to the state
    return {"messages": [answer]}


# Save interview
def save_interview(state: AnalystInterviewState):
    """
    Save the interview.
    """

    # Get the data from the state
    messages = state["messages"]

    # Convert the messages to a string
    interview = get_buffer_string(messages)

    return {"interview": interview}


# Write section
def write_section(state: AnalystInterviewState):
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

    # Generate section.
    # This model thinks by default, and the shared client stops at 1024 tokens.
    # Long interviews spend that budget on reasoning and return an empty answer.
    # Task 9 replaces this NVIDIA-only call with invoke_section().
    section = _chat_model().with_thinking_mode(enabled=False).invoke(
        [
            SystemMessage(content=system_message),
            HumanMessage(content=f"Use this source to write your section: {context}"),
        ],
        max_tokens=4096,
    )

    content = section.content
    if isinstance(content, list):
        content = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    text = (content or "").strip()
    if not text:
        text = (section.additional_kwargs.get("reasoning_content") or "").strip()

    return {"section": [text]}


# Write report
def write_report(state: ResearchReportState):
    """
    Write the report
    """
    # Full set of sections
    sections = state["sections"]
    topic = state["topic"]

    # Concat all sections together
    formatted_str_sections = "\n\n".join([f"{section}" for section in sections])

    # Create a system message for report writer instructions
    system_message = REPORT_WRITER_INSTRUCTIONS.format(topic=topic, context=formatted_str_sections)

    # Generate the report
    report = _chat_model().invoke([SystemMessage(content=system_message)] + [HumanMessage(content="Write a report based upon these memos.")])

    return {"content": report.content}


# Write introduction
def write_introduction(state: ResearchReportState):
    """
    Write the introduction for the report.
    """

    # Get the data from the state
    topic = state["topic"]
    sections = state["sections"]

    # Concat all sections together
    formatted_str_sections = "\n\n".join([f"{section}" for section in sections])

    # Create a system message for introduction and conclusion instructions
    instructions = INTRO_CONCLUSION_INSTRUCTIONS.format(topic=topic, formatted_str_sections=formatted_str_sections)

    # Generate the introduction
    introduction = _chat_model().invoke([instructions] + [HumanMessage(content="Write the report introduction")])

    return {"introduction": introduction.content}


# Write conclusion
def write_conclusion(state: ResearchReportState):
    """
    Write the conclusion for the report.
    """

    # Get the data from the state
    topic = state["topic"]
    sections = state["sections"]

    # Concat all sections together
    formatted_str_sections = "\n\n".join([f"{section}" for section in sections])

    # Create a system message for introduction and conclusion instructions
    instructions = INTRO_CONCLUSION_INSTRUCTIONS.format(topic=topic, formatted_str_sections=formatted_str_sections)

    # Generate the conclusion
    conclusion = _chat_model().invoke([instructions] + [HumanMessage(content="Write the report conclusion")])

    return {"conclusion": conclusion.content}


# Assemble report
def assemble_report(state: ResearchReportState):
    """ The "reduce" step: gather the sections, combine them, and add the intro and conclusion """

    # Get the data from the state
    content = state["content"]
    introduction = state["introduction"]
    conclusion = state["conclusion"]

    # Remove the "## Insights" header if it exists
    if content.startswith("## Insights"):
        content = content.strip("## Insights")

    # Remove the "## Sources" header if it exists
    if "## Sources" in content:
        try:
            content, sources = content.split("\n## Sources\n")
        except:
            sources = None
    # If there is no "## Sources" header, set sources to None
    else:
        sources = None

    # Combine the introduction, content, and conclusion into a final report
    final_report = introduction + "\n\n---\n\n" + content + "\n\n---\n\n" + conclusion

    # If there are sources, add them to the final report
    if sources is not None:
        final_report += "\n\n## Sources\n" + sources

    return {"final_report": final_report}
