from langgraph.graph import END, START, StateGraph

from huddle_desk.llm import LLM_RETRY
from huddle_desk.nodes import generate_analysts, review_analysts
from huddle_desk.routing import route_after_review
from huddle_desk.states import AnalystReviewState

# Create graph builder
analyst_builder = StateGraph(AnalystReviewState)

analyst_builder.set_node_defaults(retry_policy=LLM_RETRY)

# Add nodes
analyst_builder.add_node("generate_analysts", generate_analysts)
analyst_builder.add_node("review_analysts", review_analysts)

# Add edges
analyst_builder.add_edge(START, "generate_analysts")
analyst_builder.add_edge("generate_analysts", "review_analysts")
analyst_builder.add_conditional_edges("review_analysts", route_after_review)

# Compile graph
graph = analyst_builder.compile()
