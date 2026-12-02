import operator
from typing import List

from langgraph.graph import MessagesState
from typing_extensions import Annotated, NotRequired, TypedDict

from huddle_desk.objects import Analyst

# The name the expert's answers carry on their AIMessages
EXPERT_NAME = "expert"


class AnalystReviewState(TypedDict):
    topic: str
    max_analysts: int
    human_feedback: str
    analysts: NotRequired[List[Analyst]]


class AnalystInterviewState(MessagesState):
    max_turns: int  # Maximum number of expert answers in the interview
    search_results: Annotated[list, operator.add]  # Formatted search results for the current turn
    analyst: Analyst  # The Analyst assigned to interview
    memos: Annotated[list, operator.add]  # One section memo per interview; shared with the parent graph


class ResearchReportState(TypedDict):
    topic: str  # The topic of the research
    max_analysts: int  # The maximum number of analysts to interview
    human_feedback: str  # The human feedback to guide the interview
    analysts: List[Analyst]  # The list of analysts to interview
    memos: Annotated[list, operator.add]  # Section memos collected from every interview
    introduction: str  # The introduction of the final report
    content: str  # The content of the final report
    conclusion: str  # The conclusion of the final report
    final_report: str  # The final report to be sent to the user
