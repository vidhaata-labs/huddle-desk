import operator
from typing import List

from langgraph.graph import MessagesState
from typing_extensions import Annotated, NotRequired, TypedDict

from huddle_desk.objects import Analyst


class AnalystReviewState(TypedDict):
    topic: str
    max_analysts: int
    human_feedback: str
    analysts: NotRequired[List[Analyst]]


class AnalystInterviewState(MessagesState):
    max_turns: int  # Maximum number of turns of the conversation
    context: Annotated[list, operator.add]  # Source of documentation
    analyst: Analyst  # The Analyst assigned to interview
    interview: str  # The interview transcript
    section: list  # The key duplicated in the outer state for the `Send` API


class ResearchReportState(TypedDict):
    topic: str  # The topic of the research
    max_analysts: int  # The maximum number of analysts to interview
    human_feedback: str  # The human feedback to guide the interview
    analysts: List[Analyst]  # The list of analysts to interview
    sections: Annotated[list, operator.add]  # Collected section memos from the interviews
    introduction: str  # The introduction of the final report
    content: str  # The content of the final report
    conclusion: str  # The conclusion of the final report
    final_report: str  # The final report to be sent to the user
