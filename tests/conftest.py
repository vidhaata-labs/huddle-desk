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
def _no_real_laya(monkeypatch):
    """Tests must never load Laya (torch and a checkpoint download). Patch decisions._load."""
    if os.environ.get("RUN_LAYA_TESTS") == "1":
        return

    def _blocked(*args, **kwargs):
        raise RuntimeError("tests must not load Laya; patch decisions._load or set RUN_LAYA_TESTS=1")

    monkeypatch.setattr("huddle_desk.decisions._load", _blocked)
