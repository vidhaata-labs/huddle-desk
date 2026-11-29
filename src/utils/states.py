from typing import List

from typing_extensions import TypedDict

from .objects import Analyst


class GenerateAnalystsState(TypedDict):
    topic: str
    max_analysts: int
    human_feedback: str
    analysts: List[Analyst]
