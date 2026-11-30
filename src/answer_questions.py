
# Create graph builder
from langgraph.graph import END, START, StateGraph

from utils.edges import route_messages
from utils.nodes import generate_questions, search_web_1, search_web_2, generate_answer, save_interview, write_section
from utils.states import InterviewState

# Create graph builder
interview_builder = StateGraph(InterviewState)

# Add Nodes
interview_builder.add_node("ask_question", generate_questions)
interview_builder.add_node("search_web_1", search_web_1)
interview_builder.add_node("search_web_2", search_web_2)
interview_builder.add_node("answer_question", generate_answer)
interview_builder.add_node("save_interview", save_interview)
interview_builder.add_node("write_section", write_section)

# Add Edges
interview_builder.add_edge(START, "ask_question")
interview_builder.add_edge("ask_question", "search_web_1")
interview_builder.add_edge("ask_question", "search_web_2")
interview_builder.add_edge("search_web_1", "answer_question")
interview_builder.add_edge("search_web_2", "answer_question")
interview_builder.add_conditional_edges("answer_question", route_messages, ['ask_question', 'save_interview'])
interview_builder.add_edge("save_interview", "write_section")
interview_builder.add_edge("write_section", END)

# Compile graph
graph = interview_builder.compile()