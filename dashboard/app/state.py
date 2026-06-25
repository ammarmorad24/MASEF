"""Session state, stage enum, and transitions for the MASEF dashboard."""

from __future__ import annotations

from enum import Enum

import streamlit as st


class Stage(str, Enum):
    UPLOAD = "upload"
    VALIDATE = "validate"
    CONFIGURE = "configure"
    RUNNING = "running"
    RESULTS = "results"


STAGE_ORDER = (
    Stage.UPLOAD,
    Stage.VALIDATE,
    Stage.CONFIGURE,
    Stage.RUNNING,
    Stage.RESULTS,
)

STAGE_LABELS = {
    Stage.UPLOAD: "Upload",
    Stage.VALIDATE: "Validate",
    Stage.CONFIGURE: "Configure",
    Stage.RUNNING: "Running",
    Stage.RESULTS: "Results",
}

DEFAULTS = {
    "stage": Stage.UPLOAD,
    "trace_json": None,
    "trace_name": None,
    "trace_path": None,
    "validation": None,
    "capability": None,
    "selection": None,
    "run_id": None,
    "run_dir": None,
    "run_status": None,
    "results": None,
}


def init_state() -> None:
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value


def current_stage() -> Stage:
    return st.session_state.get("stage", Stage.UPLOAD)


def goto(stage: Stage) -> None:
    st.session_state["stage"] = stage


def reset() -> None:
    for key, value in DEFAULTS.items():
        st.session_state[key] = value


def can_navigate_to(stage: Stage) -> bool:
    if current_stage() == Stage.RUNNING:
        return False
    target_index = STAGE_ORDER.index(stage)
    current_index = STAGE_ORDER.index(current_stage())
    return target_index <= current_index
