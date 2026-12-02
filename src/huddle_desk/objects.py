from pydantic import BaseModel, Field
from typing import List

# The Analyst class
class Analyst (BaseModel):
    affiliation: str = Field(description="The primary affiliation of the analyst.")
    name: str = Field(description="The name of the analyst.")
    role: str = Field(description="The role of the analyst in the context of the topic.")
    description: str = Field(description="A brief description of the analyst focus, concerns and motives.")

    @property
    def persona(self) -> str:
        return f"Name: {self.name}\nRole: {self.role}\nAffiliation: {self.affiliation}\nDescription: {self.description}"

# The AnalystPanel class (the list of analysts the model returns)
class AnalystPanel (BaseModel):
    analysts: List[Analyst] = Field(description="The comprehensive list of analysts with their roles and affiliations.")

# The Search Query class
class SearchQuery (BaseModel):
    query: str = Field(description="The search query for retrieval.")