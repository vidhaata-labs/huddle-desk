import json
import logging
from pathlib import Path

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from huddle_desk.objects import Analyst

ROOT = Path(__file__).resolve().parents[1]


def test_langgraph_json_allowlists_the_analyst_type():
    cfg = json.loads((ROOT / "langgraph.json").read_text(encoding="utf-8"))
    allowed = cfg["checkpointer"]["serde"]["allowed_msgpack_modules"]
    assert ["huddle_desk.objects", "Analyst"] in allowed


def test_analyst_round_trips_without_unregistered_warning(caplog):
    serde = JsonPlusSerializer(allowed_msgpack_modules=[("huddle_desk.objects", "Analyst")])
    analyst = Analyst(affiliation="X", name="A", role="R", description="D")
    data = serde.dumps_typed(analyst)
    with caplog.at_level(logging.WARNING):
        restored = serde.loads_typed(data)
    assert restored == analyst
    assert "unregistered" not in caplog.text
