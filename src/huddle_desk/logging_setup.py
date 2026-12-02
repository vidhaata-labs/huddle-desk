"""Console and daily rolling-file logging for huddle-desk.

``configure_logging`` is idempotent: a handler is added only if the root logger
does not already have one with the same name.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import TimedRotatingFileHandler
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # avoid a cycle: config imports this module
    from huddle_desk.config import Settings

LOG_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"
CONSOLE_HANDLER_NAME = "huddle_desk_console"
FILE_HANDLER_NAME = "huddle_desk_file"
LOG_FILE_NAME = "huddle-desk.log"


def configure_logging(settings: Settings) -> None:
    """Set the root log level and attach the console and rolling-file handlers."""
    root = logging.getLogger()
    root.setLevel(settings.log_level)
    existing = {handler.name for handler in root.handlers}
    formatter = logging.Formatter(LOG_FORMAT)

    if CONSOLE_HANDLER_NAME not in existing:
        console = logging.StreamHandler(sys.stdout)
        console.name = CONSOLE_HANDLER_NAME
        console.setFormatter(formatter)
        root.addHandler(console)

    if FILE_HANDLER_NAME not in existing:
        settings.log_dir.mkdir(parents=True, exist_ok=True)
        rolling = TimedRotatingFileHandler(
            settings.log_dir / LOG_FILE_NAME,
            when="midnight",
            backupCount=settings.log_retention_days,
            encoding="utf-8",
        )
        rolling.name = FILE_HANDLER_NAME
        rolling.setFormatter(formatter)
        root.addHandler(rolling)
