"""Structured logging helpers for the ML backend."""

import logging
from pathlib import Path
from typing import Optional

LOGGER_ROOT = "pumpsensor.ml"

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Return a child logger of the ML root logger (e.g. ``pumpsensor.ml.data``)."""
    return logging.getLogger(f"{LOGGER_ROOT}.{name}")


def configure_logging(log_file: Optional[Path] = None, level: int = logging.INFO) -> None:
    """Attach console (and optionally file) handlers to the ML root logger.

    Safe to call repeatedly: handlers are replaced, never duplicated.
    Library modules only *use* loggers; applications / the CLI configure them.
    """
    root = logging.getLogger(LOGGER_ROOT)
    root.setLevel(level)
    root.propagate = False

    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(_FORMAT)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
