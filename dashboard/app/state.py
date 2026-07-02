"""Session state, workflow/stage enums, and transitions for the MASEF dashboard.

Architecture: a launcher (HOME) + two independent workflows (EVALUATE, ANALYZE),
each with its own stage enum and state keys.
"""

from __future__ import annotations

from enum import Enum

import streamlit as st


# ── Workflow ─────────────────────────────────────────────────────────

class Workflow(str, Enum):
    HOME = "home"
    EVALUATE = "evaluate"
    ANALYZE = "analyze"


# ── Evaluate workflow stages ─────────────────────────────────────────

class EvalStage(str, Enum):
    UPLOAD = "upload"
    VALIDATE = "validate"
    CONFIGURE = "configure"
    RUNNING = "running"
    RESULTS = "results"


EVAL_STAGE_ORDER = (
    EvalStage.UPLOAD,
    EvalStage.VALIDATE,
    EvalStage.CONFIGURE,
    EvalStage.RUNNING,
    EvalStage.RESULTS,
)

EVAL_STAGE_LABELS = {
    EvalStage.UPLOAD: "Upload",
    EvalStage.VALIDATE: "Validate",
    EvalStage.CONFIGURE: "Configure",
    EvalStage.RUNNING: "Running",
    EvalStage.RESULTS: "Results",
}

# backward-compat aliases used by existing stages
Stage = EvalStage
STAGE_ORDER = EVAL_STAGE_ORDER
STAGE_LABELS = EVAL_STAGE_LABELS


# ── Analyze workflow stages ──────────────────────────────────────────

class AnalyzeStage(str, Enum):
    LOAD = "load"
    EXPLORE = "explore"


ANALYZE_STAGE_ORDER = (AnalyzeStage.LOAD, AnalyzeStage.EXPLORE)

ANALYZE_STAGE_LABELS = {
    AnalyzeStage.LOAD: "Load",
    AnalyzeStage.EXPLORE: "Explore",
}


# ── Defaults ─────────────────────────────────────────────────────────

EVAL_DEFAULTS = {
    "stage": EvalStage.UPLOAD,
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

ANALYZE_DEFAULTS = {
    "analyze_stage": AnalyzeStage.LOAD,
    "analyze_run_dir": None,
    "analyze_run_meta": None,
}

_GLOBAL_DEFAULTS = {
    "workflow": Workflow.HOME,
    **EVAL_DEFAULTS,
    **ANALYZE_DEFAULTS,
}


# ── Init / query ─────────────────────────────────────────────────────

def init_state() -> None:
    for key, value in _GLOBAL_DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value


def current_workflow() -> Workflow:
    return st.session_state.get("workflow", Workflow.HOME)


def set_workflow(wf: Workflow) -> None:
    st.session_state["workflow"] = wf


# ── Evaluate helpers (backward-compat) ───────────────────────────────

def current_stage() -> EvalStage:
    return st.session_state.get("stage", EvalStage.UPLOAD)


def goto(stage: EvalStage) -> None:
    st.session_state["stage"] = stage


def reset_evaluate() -> None:
    for key, value in EVAL_DEFAULTS.items():
        st.session_state[key] = value


def can_navigate_to(stage: EvalStage) -> bool:
    if current_stage() == EvalStage.RUNNING:
        return False
    target_index = EVAL_STAGE_ORDER.index(stage)
    current_index = EVAL_STAGE_ORDER.index(current_stage())
    return target_index <= current_index


# backward-compat alias
reset = reset_evaluate


# ── Analyze helpers ──────────────────────────────────────────────────

def current_analyze_stage() -> AnalyzeStage:
    return st.session_state.get("analyze_stage", AnalyzeStage.LOAD)


def goto_analyze(stage: AnalyzeStage) -> None:
    st.session_state["analyze_stage"] = stage


def reset_analyze() -> None:
    for key, value in ANALYZE_DEFAULTS.items():
        st.session_state[key] = value


# ── Go home ──────────────────────────────────────────────────────────

def go_home() -> None:
    st.session_state["workflow"] = Workflow.HOME
