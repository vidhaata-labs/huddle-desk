from typing_extensions import NotRequired, TypedDict, Annotated
from typing import List
from langgraph.graph import MessagesState

from .objects import Analyst

import operator

class GenerateAnalystsState(TypedDict):
    topic: str
    max_analysts: int
    human_feedback: str
    analysts: NotRequired[List[Analyst]]

class InterviewState(MessagesState):
    max_turns: int # Maximum number of turns of the conversation
    context: Annotated[list, operator.add] # Source of documentation
    analyst: Analyst # The Analyst assigned to interview
    interview: str # The interview transcript
    section: list # The fiinal key we duplicate in outer state for `send` API

class ResearchGraphState(TypedDict):
    topic: str # The topic of the research
    max_analysts: int # The maximum number of analysts to interview
    human_feedback: str # The human feedback to guide the interview
    analysts: List[Analyst] # The list of analysts to interview
    sections: Annotated[list, operator.add] # The final key we duplicate in outer state for `send` API
    introduction: str # The introduction of the final report
    content: str # The content of the final report
    conclusion: str # The conclusion of the final report
    final_report: str # The final report to be sent to the user

    