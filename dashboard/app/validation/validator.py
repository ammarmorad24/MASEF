"""Level 0 structural validation against masef_trace.schema.json."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

_SCHEMA_PATH = Path(__file__).resolve().parents[3] / "tracing" / "masef_trace.schema.json"


@lru_cache(maxsize=1)
def _validator() -> Draft202012Validator:
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def _format_path(error) -> str:
    parts = []
    for token in error.absolute_path:
        if isinstance(token, int):
            parts.append(f"[{token}]")
        elif parts:
            parts.append(f".{token}")
        else:
            parts.append(str(token))
    return "".join(parts) or "<root>"


def _humanize(error) -> dict[str, str]:
    path = _format_path(error)
    message = error.message
    if error.validator == "required":
        missing = error.message.split("'")
        field = missing[1] if len(missing) > 1 else "field"
        if path == "<root>" and field == "agents_registry":
            message = "agents_registry is missing — every MASEF trace must list its agents."
        elif path == "<root>" and field == "sessions":
            message = "sessions is missing — a trace needs at least one runtime session."
        else:
            message = f"{field} is required but missing."
    elif error.validator == "type":
        expected = error.validator_value
        got = type(error.instance).__name__
        message = f"{path} expected type {expected}, got {got}."
    elif error.validator == "minItems":
        message = f"{path} must not be empty."
    return {"path": path, "message": message}


def validate_l0(trace: Any) -> dict:
    if not isinstance(trace, dict):
        return {
            "valid": False,
            "level": "L0",
            "errors": [{"path": "<root>", "message": "Trace must be a JSON object."}],
            "warnings": [],
        }

    errors = sorted(_validator().iter_errors(trace), key=lambda e: list(e.absolute_path))
    formatted = [_humanize(error) for error in errors]
    return {
        "valid": not formatted,
        "level": "L0",
        "errors": formatted,
        "warnings": [],
    }
