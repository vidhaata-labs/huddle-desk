from langgraph.graph import END, START, StateGraph

from huddle_desk.graphs.analyst_interview import interview_builder
from huddle_desk.graphs.analyst_review import analyst_builder
from huddle_desk.graphs.report_writer import report_writer_builder
from huddle_desk.routing import dispatch_interviews
from huddle_desk.states import ResearchPipelineState

# Create a builder
builder = StateGraph(ResearchPipelineState)

# Add nodes
builder.add_node("review_panel", analyst_builder.compile())
builder.add_node("run_interview", interview_builder.compile())
builder.add_node("compose_report", report_writer_builder.compile())

# Add edges
builder.add_edge(START, "review_panel")
builder.add_conditional_edges("review_panel", dispatch_interviews, ["run_interview"])
builder.add_edge("run_interview", "compose_report")
builder.add_edge("compose_report", END)

# Compile graph
graph = builder.compile()
