from utils.nodes import create_analysts, human_feedback
from utils.states import GenerateAnalystsState
from utils.edges import should_continue
from langgraph.graph import START, END, StateGraph

from dotenv import load_dotenv

load_dotenv()

# Create graph builder
analyst_builder = StateGraph(GenerateAnalystsState)

# Add Nodes
analyst_builder.add_node("create_analysts", create_analysts)
analyst_builder.add_node("human_feedback", human_feedback)

# Add Edges
analyst_builder.add_edge(START, "create_analysts")
analyst_builder.add_edge("create_analysts", "human_feedback")
analyst_builder.add_conditional_edges("human_feedback", should_continue)

# Compile graph
graph = analyst_builder.compile()