import logging
import os

import pytest


@pytest.fixture(autouse=True)
def _isolate_logging(tmp_path, monkeypatch):
    """Keep tests out of the repo's logs/ folder, and remove huddle handlers afterwards."""
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    yield
    root = logging.getLogger()
    for handler in list(root.handlers):
        if handler.name and handler.name.startswith("huddle_desk_"):
            root.removeHandler(handler)
            handler.close()


@pytest.fixture(autouse=True)
def _isolated_laya_switches(monkeypatch):
    """Keep the optional Laya switches off, and drop cached settings, for every test."""
    from huddle_desk.config import get_settings

    monkeypatch.setenv("LAYA_EARLY_STOP", "false")
    monkeypatch.setenv("LAYA_SOURCE_FILTER", "false")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def keyword_approval(monkeypatch):
    """Stand in for Laya's approval reading: 'yes' and 'approve' approve, anything else revises."""
    from huddle_desk import decisions

    def _read(reply):
        outcome = "approve" if reply.strip().lower() in ("yes", "approve") else "revise"
        return decisions.ApprovalDecision(outcome, 1.0)

    monkeypatch.setattr(decisions, "read_approval", _read)


@pytest.fixture(autouse=True)
def _no_real_laya(monkeypatch):
    """Tests must never load Laya (torch and a checkpoint download). Patch decisions._load."""
    if os.environ.get("RUN_LAYA_TESTS") == "1":
        return

    def _blocked(*args, **kwargs):
        raise RuntimeError("tests must not load Laya; patch decisions._load or set RUN_LAYA_TESTS=1")

    monkeypatch.setattr("huddle_desk.decisions._load", _blocked)
