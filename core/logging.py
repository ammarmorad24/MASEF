"""
MASEF Logging Helper
=====================

Lightweight logging facade for MASEF entry points. Provides a single
``masef`` logger plus tiny argparse helpers so every CLI gets a consistent
``--quiet`` / ``--log-level`` interface.

New code should call::

    from core.logging import get_logger
    log = get_logger(__name__)
    log.info("running fact extraction…")

…instead of ``print()``. The legacy ``print()`` calls peppered through the
layer code are still supported — they just bypass the log-level gate. To
silence them too, route them through :func:`info` from this module.

The helper is intentionally minimal: a stderr stream handler, ISO-style
timestamps, level names. No JSON, no rotation, no third-party deps.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional

_DEFAULT_FORMAT = "%(asctime)s %(levelname)-7s %(name)s | %(message)s"
_DEFAULT_DATEFMT = "%H:%M:%S"


def _resolve_default_level() -> str:
    """Pick the default log level from ``$MASEF_LOG_LEVEL`` or ``INFO``."""
    raw = os.environ.get("MASEF_LOG_LEVEL", "INFO").strip().upper()
    if raw not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        return "INFO"
    return raw


def configure_logging(
    level: Optional[str] = None,
    *,
    quiet: bool = False,
    fmt: Optional[str] = None,
    datefmt: Optional[str] = None,
) -> logging.Logger:
    """Initialise the ``masef`` root logger and return it.

    Idempotent — calling this twice replaces the existing handler rather
    than stacking duplicates. The default level is resolved from
    ``$MASEF_LOG_LEVEL`` (case-insensitive) and falls back to ``INFO``.
    """
    if quiet:
        resolved = "ERROR"
    else:
        resolved = (level or _resolve_default_level()).upper()

    numeric = getattr(logging, resolved, logging.INFO)

    root = logging.getLogger("masef")
    root.setLevel(numeric)
    root.propagate = False

    # Reset handlers so re-calling configure_logging() doesn't duplicate output.
    for handler in list(root.handlers):
        root.removeHandler(handler)

    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setLevel(numeric)
    handler.setFormatter(
        logging.Formatter(
            fmt or _DEFAULT_FORMAT,
            datefmt=datefmt or _DEFAULT_DATEFMT,
        )
    )
    root.addHandler(handler)
    return root


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Return a child of the ``masef`` logger (auto-configured on first call)."""
    if not logging.getLogger("masef").handlers:
        configure_logging()
    if not name:
        return logging.getLogger("masef")
    if name.startswith("masef."):
        return logging.getLogger(name)
    return logging.getLogger(f"masef.{name}")


def add_logging_args(parser) -> None:
    """Attach ``--quiet`` and ``--log-level`` flags to ``parser``."""
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        default=False,
        help="Suppress informational logs (errors only).",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help=(
            "Logging verbosity. Overrides $MASEF_LOG_LEVEL. "
            "Mutually exclusive with --quiet (quiet wins)."
        ),
    )


def configure_from_args(args) -> logging.Logger:
    """Resolve logging from an argparse ``Namespace`` (uses add_logging_args)."""
    return configure_logging(
        level=getattr(args, "log_level", None),
        quiet=getattr(args, "quiet", False),
    )


__all__ = [
    "add_logging_args",
    "configure_from_args",
    "configure_logging",
    "get_logger",
]