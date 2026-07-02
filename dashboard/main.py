"""MASEF dashboard entry point: page config, theme, two-level workflow router."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_DASHBOARD_DIR = Path(__file__).resolve().parent
if str(_DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(_DASHBOARD_DIR))

from app.state import (
    Workflow,
    EvalStage,
    AnalyzeStage,
    current_workflow,
    current_stage,
    current_analyze_stage,
    init_state,
)
from app.theme import inject_theme
from app.shell import render_topbar
from app.stages import configure, results, running, upload, validate
from app.stages import home
from app.stages.analyze import load as analyze_load, explore as analyze_explore

_EVAL_ROUTES = {
    EvalStage.UPLOAD: upload.render,
    EvalStage.VALIDATE: validate.render,
    EvalStage.CONFIGURE: configure.render,
    EvalStage.RUNNING: running.render,
    EvalStage.RESULTS: results.render,
}

_ANALYZE_ROUTES = {
    AnalyzeStage.LOAD: analyze_load.render,
    AnalyzeStage.EXPLORE: analyze_explore.render,
}


def main() -> None:
    st.set_page_config(page_title="MASEF", layout="wide", initial_sidebar_state="collapsed")
    inject_theme()
    init_state()
    render_topbar()

    wf = current_workflow()
    if wf == Workflow.HOME:
        home.render()
    elif wf == Workflow.EVALUATE:
        _EVAL_ROUTES[current_stage()]()
    elif wf == Workflow.ANALYZE:
        _ANALYZE_ROUTES[current_analyze_stage()]()


if __name__ == "__main__":
    main()
