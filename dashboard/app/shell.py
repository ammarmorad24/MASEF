"""Application shell — topbar with workflow-aware breadcrumb and navigation."""

from __future__ import annotations

import streamlit as st

from app.state import (
    Workflow,
    current_workflow,
    current_stage,
    current_analyze_stage,
    go_home,
    EvalStage,
    EVAL_STAGE_ORDER,
    EVAL_STAGE_LABELS,
    AnalyzeStage,
    ANALYZE_STAGE_ORDER,
    ANALYZE_STAGE_LABELS,
)


def _eval_breadcrumb() -> str:
    active = current_stage()
    active_index = EVAL_STAGE_ORDER.index(active)
    crumbs = []
    for index, stage in enumerate(EVAL_STAGE_ORDER):
        label = EVAL_STAGE_LABELS[stage]
        if index < active_index:
            cls = "crumb done"
        elif index == active_index:
            cls = "crumb active"
        else:
            cls = "crumb"
        crumbs.append(f"<span class='{cls}'>{label}</span>")
        if index < len(EVAL_STAGE_ORDER) - 1:
            crumbs.append("<span class='sep'>›</span>")
    return "".join(crumbs)


def _analyze_breadcrumb() -> str:
    active = current_analyze_stage()
    active_index = ANALYZE_STAGE_ORDER.index(active)
    crumbs = []
    for index, stage in enumerate(ANALYZE_STAGE_ORDER):
        label = ANALYZE_STAGE_LABELS[stage]
        if index < active_index:
            cls = "crumb done"
        elif index == active_index:
            cls = "crumb active"
        else:
            cls = "crumb"
        crumbs.append(f"<span class='{cls}'>{label}</span>")
        if index < len(ANALYZE_STAGE_ORDER) - 1:
            crumbs.append("<span class='sep'>›</span>")
    return "".join(crumbs)


def _run_indicator() -> tuple[str, str]:
    status = st.session_state.get("run_status")
    stage = current_stage()
    if stage == EvalStage.RUNNING and not (isinstance(status, dict) and status.get("done")):
        return "run", "run active"
    if isinstance(status, dict) and status.get("done"):
        layers = status.get("layers", {}) or {}
        failed = [k for k, v in layers.items() if isinstance(v, dict) and not v.get("ok")]
        if failed:
            return "err", f"{len(failed)} layer error(s)"
        return "ok", "run complete"
    return "idle", "run idle"


def render_topbar() -> None:
    """Render the application topbar with workflow-aware breadcrumb."""
    wf = current_workflow()

    breadcrumb_html = ""
    runchip_html = ""
    home_btn_html = ""

    if wf == Workflow.EVALUATE:
        breadcrumb_html = f"<span class='masef-breadcrumb'>{_eval_breadcrumb()}</span>"
        dot_class, dot_label = _run_indicator()
        runchip_html = (
            f"<span class='masef-runchip'>"
            f"<span class='masef-dot {dot_class}'></span>{dot_label}</span>"
        )

    elif wf == Workflow.ANALYZE:
        breadcrumb_html = f"<span class='masef-breadcrumb'>{_analyze_breadcrumb()}</span>"

    st.markdown(
        f'<div class="masef-topbar"><div class="masef-brandgroup"><span class="masef-wordmark">MASEF</span><span class="masef-tagline">multi-agent system evaluation framework</span></div>{breadcrumb_html}{runchip_html}</div>',
        unsafe_allow_html=True,
    )

    if wf != Workflow.HOME:
        _, right = st.columns([6, 1])
        with right:
            if st.button("Home", key="topbar_home", use_container_width=True):
                go_home()
                st.rerun()
