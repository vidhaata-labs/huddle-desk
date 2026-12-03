import functools
import logging
import time

from langchain.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel
from langgraph.errors import GraphBubbleUp
from langgraph.types import interrupt

from huddle_desk import decisions
from huddle_desk.config import get_settings
from huddle_desk.llm import get_llm, invoke_writer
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
from huddle_desk.search import format_documents, run_search
from huddle_desk.states import EXPERT_NAME, AnalystInterviewState, AnalystReviewState, ReportWriterState

logger = logging.getLogger(__name__)

REVIEW_QUESTION = "Are these analysts okay for you?"
REVIEW_INSTRUCTIONS = (
    "Reply 'approve' to continue, or start with 'Please revise:' and describe the changes you want."
)
CLARIFY_QUESTION = (
    "I couldn't tell whether that's an approval. Reply 'approve' to continue, "
    "or start with 'Please revise:' and describe the changes you want."
)


def _logged(node):
    """Log a node's start, finish (with duration) and failure, then re-raise.

    GraphBubbleUp is how LangGraph pauses for human input; it is re-raised without logging.
    """

    @functools.wraps(node)
    def wrapper(state, *args, **kwargs):
        logger.info("node %s: start", node.__name__)
        started = time.perf_counter()
        try:
            result = node(state, *args, **kwargs)
        except GraphBubbleUp:
            raise
        except Exception:
            logger.exception("node %s: failed", node.__name__)
            raise
        logger.info("node %s: done in %.2fs", node.__name__, time.perf_counter() - started)
        return result

    return wrapper


def _chat_model() -> BaseChatModel:
    """The chat model for the provider configured in LLM_PROVIDER."""
    return get_llm(get_settings())


def _message_text(message) -> str:
    """The text of a model reply, joining content blocks when the reply is a list."""
    content = message.content
    if isinstance(content, list):
        content = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return (content or "").strip()


def _as_heard_by(speaker: str | None, messages: list) -> list:
    """The conversation as one speaker hears it: their own lines as the assistant, everyone else's as the user.

    Analyst and expert lines are both AIMessages; only the expert's carry a name. Sent as they are, the model
    reads the whole interview as its own monologue.
    """
    return [
        message if isinstance(message, AIMessage) and message.name == speaker else HumanMessage(_message_text(message))
        for message in messages
    ]


def _write(messages: list) -> AIMessage:
    """Ask for prose with the configured thinking mode and token cap; see invoke_writer."""
    return invoke_writer(_chat_model(), messages, get_settings())


# Nodes
# Generate analysts
@_logged
def generate_analysts(state: AnalystReviewState):
    """
    Generate the analyst panel.
    """

    # Fetch the details from the state
    topic = state["topic"]
    max_analysts = state.get("max_analysts", get_settings().default_max_analysts)
    human_feedback = state.get("human_feedback", "")

    # Enforce structured output from the llm
    structured_llm = _chat_model().with_structured_output(AnalystPanel)

    # Create a System Message for Analysts instructions
    system_message = ANALYST_INSTRUCTIONS.format(
        topic=topic,
        human_feedback=human_feedback,
        max_analysts=max_analysts,
    )
    logger.debug("generate_analysts prompt: %s", system_message)

    # Generate analysts
    panel = structured_llm.invoke(
        [
            SystemMessage(content=system_message),
            HumanMessage(content="Generate the set of analysts."),
        ]
    )
    logger.info("generate_analysts: requested=%s produced=%d", max_analysts, len(panel.analysts))
    return {"analysts": panel.analysts}


# Review analysts
@_logged
def review_analysts(state: AnalystReviewState):
    """
    This is where the human gives feedback about the analysts given.
    """

    analysts = [
        analyst.model_dump() if hasattr(analyst, "model_dump") else analyst for analyst in state.get("analysts", [])
    ]
    question = REVIEW_QUESTION
    while True:
        reply = interrupt({
            "question": question,
            "analysts": analysts,
            "instructions": REVIEW_INSTRUCTIONS,
        })

        # An empty reply, or one that is not text, approves the panel without asking Laya
        if not isinstance(reply, str) or not reply.strip():
            logger.info("review_analysts: panel approved")
            return {"human_feedback": None}

        reply = reply.strip()
        decision = decisions.read_approval(reply)
        if decision.outcome == "approve":
            logger.info("review_analysts: panel approved")
            return {"human_feedback": None}
        if decision.outcome == "revise":
            logger.info("review_analysts: revision requested")
            logger.debug("review_analysts feedback: %s", reply)
            return {"human_feedback": reply}

        logger.info("review_analysts: reply unclear, asking again")
        question = CLARIFY_QUESTION


# Generate question
@_logged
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
    question = _write([SystemMessage(content=system_message), *_as_heard_by(None, messages)])
    logger.info("generate_question: analyst=%s turn=%d", analyst.name, len(messages))
    logger.debug("generate_question text: %s", question.content)

    return {"messages": [question]}


def _filter_sources(query: str, results: list[dict], settings) -> list[dict]:
    """Keep results Laya rates relevant to the search query; if none pass, keep the best one."""
    if not settings.laya_source_filter or not results:
        return results
    scores = decisions.rate_sources(query, results)
    kept = [r for r, s in zip(results, scores) if s >= settings.laya_source_min_relevance]
    if not kept:
        kept = [results[scores.index(max(scores))]]
    logger.info("search_web: kept %d of %d sources", len(kept), len(results))
    return kept


# Search web
@_logged
def search_web(state: AnalystInterviewState):
    """
    Write one search query for the latest question and search every enabled provider with it.
    """

    # Search query
    search_query = _chat_model().with_structured_output(SearchQuery).invoke(
        [SystemMessage(content=SEARCH_INSTRUCTIONS), *state["messages"]]
    )

    settings = get_settings()
    results = run_search(search_query.query, settings)
    logger.info("search_web: results=%d", len(results))

    results = _filter_sources(search_query.query, results, settings)

    return {"search_results": [format_documents(results)]}


# Generate answer
@_logged
def generate_answer(state: AnalystInterviewState):
    """
    Generate the expert's answer to a question.
    """

    # Get the data from the state
    analyst = state["analyst"]
    messages = state["messages"]
    search_results = state["search_results"]

    if isinstance(analyst, dict):
        analyst = Analyst.model_validate(analyst)

    # Create a system message for answer instructions
    system_message = ANSWER_INSTRUCTIONS.format(
        goals=analyst.persona,
        context=search_results
    )

    # Generate answer
    answer = _write([SystemMessage(content=system_message), *_as_heard_by(EXPERT_NAME, messages)])

    # Name the message as if it is comming from an expert
    answer.name = EXPERT_NAME
    logger.info("generate_answer: analyst=%s chars=%d", analyst.name, len(str(answer.content)))
    logger.debug("generate_answer text: %s", answer.content)

    # Append the answer to the state
    return {"messages": [answer]}


# Write section
@_logged
def write_section(state: AnalystInterviewState):
    """
    Write one section memo from the interview's search results.
    """

    # Get the data from the state
    search_results = state["search_results"]
    analyst = state["analyst"]

    if isinstance(analyst, dict):
        analyst = Analyst.model_validate(analyst)

    # Create a system message for section writer instructions
    system_message = SECTION_WRITER_INSTRUCTIONS.format(
        focus=analyst.description
    )

    # Generate section. Thinking and the token cap come from settings; see invoke_writer.
    section = invoke_writer(
        _chat_model(),
        [
            SystemMessage(content=system_message),
            HumanMessage(content=f"Use this source to write your section: {search_results}"),
        ],
        get_settings(),
    )

    text = _message_text(section)
    if not text:
        text = (section.additional_kwargs.get("reasoning_content") or "").strip()

    logger.info("write_section: analyst=%s memo_chars=%d", analyst.name, len(text))
    logger.debug("write_section memo: %s", text)
    return {"memos": [text]}


# Write report
@_logged
def write_report(state: ReportWriterState):
    """
    Write the report
    """
    # Full set of memos
    memos = state["memos"]
    topic = state["topic"]

    # Concat all memos together
    memos_text = "\n\n".join([f"{memo}" for memo in memos])

    # Create a system message for report writer instructions
    system_message = REPORT_WRITER_INSTRUCTIONS.format(topic=topic, context=memos_text)

    # Generate the report. A report is much longer than a section, so it gets REPORT_MAX_TOKENS.
    settings = get_settings()
    report = invoke_writer(
        _chat_model(),
        [SystemMessage(content=system_message), HumanMessage(content="Write a report based upon these memos.")],
        settings,
        max_tokens=settings.report_max_tokens,
    )
    text = _message_text(report)
    if not text:
        # Fail loudly: an empty body used to be written silently into the final report.
        raise RuntimeError(
            f"write_report returned an empty body (provider={settings.llm_provider}, "
            f"max_tokens={settings.report_max_tokens}); raise REPORT_MAX_TOKENS, "
            "or set SECTION_THINKING_ENABLED=false on NVIDIA"
        )
    logger.info("write_report: memos=%d chars=%d", len(memos), len(text))

    return {"content": text}


# Write introduction
@_logged
def write_introduction(state: ReportWriterState):
    """
    Write the introduction for the report.
    """

    # Get the data from the state
    topic = state["topic"]
    memos = state["memos"]

    # Concat all memos together
    memos_text = "\n\n".join([f"{memo}" for memo in memos])

    # Create a system message for introduction and conclusion instructions
    instructions = INTRO_CONCLUSION_INSTRUCTIONS.format(topic=topic, formatted_str_sections=memos_text)

    # Generate the introduction
    introduction = _write([SystemMessage(content=instructions), HumanMessage(content="Write the report introduction")])
    logger.info("write_introduction: chars=%d", len(str(introduction.content)))

    return {"introduction": introduction.content}


# Write conclusion
@_logged
def write_conclusion(state: ReportWriterState):
    """
    Write the conclusion for the report.
    """

    # Get the data from the state
    topic = state["topic"]
    memos = state["memos"]

    # Concat all memos together
    memos_text = "\n\n".join([f"{memo}" for memo in memos])

    # Create a system message for introduction and conclusion instructions
    instructions = INTRO_CONCLUSION_INSTRUCTIONS.format(topic=topic, formatted_str_sections=memos_text)

    # Generate the conclusion
    conclusion = _write([SystemMessage(content=instructions), HumanMessage(content="Write the report conclusion")])
    logger.info("write_conclusion: chars=%d", len(str(conclusion.content)))

    return {"conclusion": conclusion.content}


# Assemble report
@_logged
def assemble_report(state: ReportWriterState):
    """ The "reduce" step: gather the sections, combine them, and add the intro and conclusion """

    # Get the data from the state
    content = state["content"]
    introduction = state["introduction"]
    conclusion = state["conclusion"]

    # Remove the "## Insights" heading, and nothing else, if it is at the start
    if content.startswith("## Insights"):
        content = content[len("## Insights"):]

    # Split off the "## Sources" section, if there is one
    content, separator, sources = content.partition("\n## Sources\n")
    if not separator:
        sources = None

    # Combine the introduction, content, and conclusion into a final report
    final_report = introduction + "\n\n---\n\n" + content + "\n\n---\n\n" + conclusion

    # If there are sources, add them to the final report
    if sources is not None:
        final_report += "\n\n## Sources\n" + sources

    logger.info("assemble_report: chars=%d sources=%s", len(final_report), sources is not None)
    return {"final_report": final_report}
