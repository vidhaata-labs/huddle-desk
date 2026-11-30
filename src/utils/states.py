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