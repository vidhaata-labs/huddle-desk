import importlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_langgraph_json_names_the_four_graphs():
    cfg = json.loads((ROOT / "langgraph.json").read_text(encoding="utf-8"))
    assert set(cfg["graphs"]) == {"analyst_review", "analyst_interview", "report_writer", "research_pipeline"}


@pytest.mark.parametrize("module", [
    "huddle_desk.graphs.analyst_review",
    "huddle_desk.graphs.analyst_interview",
    "huddle_desk.graphs.report_writer",
    "huddle_desk.graphs.research_pipeline",
])
def test_graph_module_imports_without_api_keys(module, monkeypatch):
    for key in ("NVIDIA_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY", "TAVILY_API_KEY", "CRW_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    mod = importlib.import_module(module)
    assert mod.graph is not None
