
# Create a builder
from langgraph.graph import END, START, StateGraph

from utils.edges import initiate_all_interviews
from utils.nodes import create_analysts, finalize_report, human_feedback, write_conclusion, write_introduction, write_report
from utils.states import ResearchGraphState

from answer_questions import interview_builder

# Create a builder
builder = StateGraph(ResearchGraphState)

# Add nodes to the graph
builder.add_node("create_analysts", create_analysts)
builder.add_node("human_feedback", human_feedback)
builder.add_node("conduct_interview", interview_builder.compile())
builder.add_node("write_report", write_report)
builder.add_node("write_introduction", write_introduction)
builder.add_node("write_conclusion", write_conclusion)
builder.add_node("finalize_report", finalize_report)

# Add edges
builder.add_edge(START, "create_analysts")
builder.add_edge("create_analysts", "human_feedback")
builder.add_conditional_edges("human_feedback", initiate_all_interviews, ["create_analysts", "conduct_interview"])
builder.add_edge("conduct_interview", "write_report")
builder.add_edge("conduct_interview", "write_introduction")
builder.add_edge("conduct_interview", "write_conclusion")
builder.add_edge(["write_report", "write_introduction", "write_conclusion"], "finalize_report")
builder.add_edge("finalize_report", END)

# compile the graph
graph = builder.compile()