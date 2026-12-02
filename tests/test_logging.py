import logging
from logging.handlers import TimedRotatingFileHandler
from huddle_desk.config import Settings
from huddle_desk.logging_setup import configure_logging


def _named(name):
    return [h for h in logging.getLogger().handlers if h.name == name]


def test_creates_log_dir_and_file_handler(tmp_path):
    log_dir = tmp_path / "logs"
    configure_logging(Settings.from_env({"LOG_DIR": str(log_dir)}))
    assert log_dir.is_dir()
    assert len(_named("huddle_desk_file")) == 1


def test_writes_to_file(tmp_path):
    log_dir = tmp_path / "logs"
    configure_logging(Settings.from_env({"LOG_DIR": str(log_dir)}))
    logging.getLogger("huddle_desk.test").info("hello-from-test")
    for h in _named("huddle_desk_file"):
        h.flush()
    assert "hello-from-test" in (log_dir / "huddle-desk.log").read_text(encoding="utf-8")


def test_retention_matches_setting(tmp_path):
    configure_logging(Settings.from_env({"LOG_DIR": str(tmp_path), "LOG_RETENTION_DAYS": "7"}))
    handler = _named("huddle_desk_file")[0]
    assert isinstance(handler, TimedRotatingFileHandler)
    assert handler.backupCount == 7


def test_second_call_adds_no_handlers(tmp_path):
    settings = Settings.from_env({"LOG_DIR": str(tmp_path)})
    configure_logging(settings)
    configure_logging(settings)
    assert len(_named("huddle_desk_console")) == 1
    assert len(_named("huddle_desk_file")) == 1
