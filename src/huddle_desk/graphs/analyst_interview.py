from langgraph.graph import END, START, StateGraph

from huddle_desk.nodes import (
    generate_answer,
    generate_question,
    save_interview,
    search_web_1,
    search_web_2,
    write_section,
)
from huddle_desk.routing import route_interview_turn
from huddle_desk.states import AnalystInterviewState

# Create graph builder
interview_builder = StateGraph(AnalystInterviewState)

# Add nodes
interview_builder.add_node("generate_question", generate_question)
interview_builder.add_node("search_web_1", search_web_1)
interview_builder.add_node("search_web_2", search_web_2)
interview_builder.add_node("generate_answer", generate_answer)
interview_builder.add_node("save_interview", save_interview)
interview_builder.add_node("write_section", write_section)

# Add edges
interview_builder.add_edge(START, "generate_question")
interview_builder.add_edge("generate_question", "search_web_1")
interview_builder.add_edge("generate_question", "search_web_2")
interview_builder.add_edge("search_web_1", "generate_answer")
interview_builder.add_edge("search_web_2", "generate_answer")
interview_builder.add_conditional_edges("generate_answer", route_interview_turn, ["generate_question", "save_interview"])
interview_builder.add_edge("save_interview", "write_section")
interview_builder.add_edge("write_section", END)

# Compile graph
graph = interview_builder.compile()
