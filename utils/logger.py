# -*- coding: utf-8 -*-
"""
logger.py — Centralized Logging Configuration.

Provides a factory function to create module-level loggers with a consistent
format across the entire project. Replaces raw ``print()`` calls with
structured, leveled log output.

Usage:
    from utils.logger import get_logger
    logger = get_logger(__name__)
    logger.info("Model training started")
"""

import logging
import sys
from typing import Optional


def get_logger(name: str, level: Optional[int] = None) -> logging.Logger:
    """Create and return a configured logger for the given module.

    If the logger already has handlers (e.g., from a previous call), it is
    returned as-is to prevent duplicate log messages.

    Args:
        name: The logger name — typically ``__name__`` of the calling module.
        level: Optional logging level override (e.g., ``logging.DEBUG``).
               Defaults to ``logging.INFO``.

    Returns:
        A ``logging.Logger`` instance configured with a stream handler and
        a consistent formatting template.

    Example:
        >>> logger = get_logger("src.model")
        >>> logger.info("Training complete")
        2026-05-24 01:30:00 | INFO     | src.model        | Training complete
    """
    logger = logging.getLogger(name)

    # Prevent adding duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    logger.setLevel(level or logging.INFO)

    # ── Console Handler ───────────────────────────────────────────────────
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level or logging.INFO)

    # ── Format ────────────────────────────────────────────────────────────
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)-16s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger
