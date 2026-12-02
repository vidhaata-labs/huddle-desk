import logging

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
