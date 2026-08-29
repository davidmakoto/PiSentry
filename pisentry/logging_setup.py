"""Logging configuration shared by the CLI and the ASGI app."""

from __future__ import annotations

import logging
import sys

_FORMAT = "%(asctime)s %(levelname)-7s %(name)-24s %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"


def configure_logging(level: str = "INFO") -> None:
    """Install a single stderr handler at ``level``.

    Safe to call more than once; existing handlers are replaced so uvicorn's
    default configuration does not end up duplicating every line.
    """
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
    root.addHandler(handler)
    root.setLevel(level)
    # These are chatty at DEBUG and rarely useful for this app.
    logging.getLogger("uvicorn.access").setLevel(max(logging.INFO, root.level))
    logging.getLogger("multipart").setLevel(logging.INFO)
