from langgraph.graph import END, START, StateGraph

from huddle_desk.llm import LLM_RETRY
from huddle_desk.nodes import assemble_report, write_conclusion, write_introduction, write_report
from huddle_desk.states import ReportWriterInput, ReportWriterOutput, ReportWriterState

# Create graph builder. The input and output schemas keep the subgraph's memos from being returned to the parent.
report_writer_builder = StateGraph(ReportWriterState, input_schema=ReportWriterInput, output_schema=ReportWriterOutput)

report_writer_builder.set_node_defaults(retry_policy=LLM_RETRY)

# Add nodes
report_writer_builder.add_node("write_report", write_report)
report_writer_builder.add_node("write_introduction", write_introduction)
report_writer_builder.add_node("write_conclusion", write_conclusion)
report_writer_builder.add_node("assemble_report", assemble_report)

# Add edges: the three parts are written in parallel, then joined into the final report
report_writer_builder.add_edge(START, "write_report")
report_writer_builder.add_edge(START, "write_introduction")
report_writer_builder.add_edge(START, "write_conclusion")
report_writer_builder.add_edge(["write_report", "write_introduction", "write_conclusion"], "assemble_report")
report_writer_builder.add_edge("assemble_report", END)

# Compile graph
graph = report_writer_builder.compile()
