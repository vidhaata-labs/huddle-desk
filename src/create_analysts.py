from utils.nodes import create_analysts
from utils.states import GenerateAnalystsState

from langgraph.graph import START, END, StateGraph

from dotenv import load_dotenv

load_dotenv()

# Create the graph
builder = StateGraph(GenerateAnalystsState)

# Add Nodes
builder.add_node("create_analysts", create_analysts)

# Add Edges
builder.add_edge(START, "create_analysts")
builder.add_edge("create_analysts", END)

# Compile the graph
graph = builder.compile()