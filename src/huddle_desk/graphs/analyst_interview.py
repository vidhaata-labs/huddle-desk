from langgraph.graph import END, START, StateGraph

from huddle_desk.llm import LLM_RETRY
from huddle_desk.nodes import generate_answer, generate_question, search_web, write_section
from huddle_desk.routing import route_after_question, route_interview_turn
from huddle_desk.states import AnalystInterviewState

# Create graph builder
interview_builder = StateGraph(AnalystInterviewState)

interview_builder.set_node_defaults(retry_policy=LLM_RETRY)

# Add nodes
interview_builder.add_node("generate_question", generate_question)
interview_builder.add_node("search_web", search_web)
interview_builder.add_node("generate_answer", generate_answer)
interview_builder.add_node("write_section", write_section)

# Add edges
interview_builder.add_edge(START, "generate_question")
interview_builder.add_conditional_edges("generate_question", route_after_question, ["search_web", "write_section"])
interview_builder.add_edge("search_web", "generate_answer")
interview_builder.add_conditional_edges("generate_answer", route_interview_turn, ["generate_question", "write_section"])
interview_builder.add_edge("write_section", END)

# Compile graph
graph = interview_builder.compile()
