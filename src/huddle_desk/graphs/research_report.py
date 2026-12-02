from langgraph.graph import END, START, StateGraph

from huddle_desk.graphs.analyst_interview import interview_builder
from huddle_desk.nodes import (
    assemble_report,
    generate_analysts,
    review_analysts,
    write_conclusion,
    write_introduction,
    write_report,
)
from huddle_desk.routing import dispatch_interviews
from huddle_desk.states import ResearchReportState

# Create a builder
builder = StateGraph(ResearchReportState)

# Add nodes
builder.add_node("generate_analysts", generate_analysts)
builder.add_node("review_analysts", review_analysts)
builder.add_node("run_interview", interview_builder.compile())
builder.add_node("write_report", write_report)
builder.add_node("write_introduction", write_introduction)
builder.add_node("write_conclusion", write_conclusion)
builder.add_node("assemble_report", assemble_report)

# Add edges
builder.add_edge(START, "generate_analysts")
builder.add_edge("generate_analysts", "review_analysts")
builder.add_conditional_edges("review_analysts", dispatch_interviews, ["generate_analysts", "run_interview"])
builder.add_edge("run_interview", "write_report")
builder.add_edge("run_interview", "write_introduction")
builder.add_edge("run_interview", "write_conclusion")
builder.add_edge(["write_report", "write_introduction", "write_conclusion"], "assemble_report")
builder.add_edge("assemble_report", END)

# Compile graph
graph = builder.compile()
