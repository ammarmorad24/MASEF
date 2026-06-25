"""MASEF dashboard entry point: page config, theme, stage router."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_DASHBOARD_DIR = Path(__file__).resolve().parent
if str(_DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(_DASHBOARD_DIR))

from app.state import Stage, STAGE_LABELS, STAGE_ORDER, current_stage, init_state
from app.theme import inject_theme
from app.stages import configure, results, running, upload, validate

_ROUTES = {
    Stage.UPLOAD: upload.render,
    Stage.VALIDATE: validate.render,
    Stage.CONFIGURE: configure.render,
    Stage.RUNNING: running.render,
    Stage.RESULTS: results.render,
}


def _run_indicator() -> tuple[str, str]:
    status = st.session_state.get("run_status")
    stage = current_stage()
    if stage == Stage.RUNNING and not (isinstance(status, dict) and status.get("done")):
        return "run", "run active"
    if isinstance(status, dict) and status.get("done"):
        layers = status.get("layers", {}) or {}
        failed = [k for k, v in layers.items() if isinstance(v, dict) and not v.get("ok")]
        if failed:
            return "err", f"{len(failed)} layer error(s)"
        return "ok", "run complete"
    return "idle", "run idle"


def _topbar() -> None:
    active = current_stage()
    active_index = STAGE_ORDER.index(active)
    crumbs = []
    for index, stage in enumerate(STAGE_ORDER):
        label = STAGE_LABELS[stage]
        if index < active_index:
            cls = "crumb done"
        elif index == active_index:
            cls = "crumb active"
        else:
            cls = "crumb"
        crumbs.append(f"<span class='{cls}'>{label}</span>")
        if index < len(STAGE_ORDER) - 1:
            crumbs.append("<span class='sep'>›</span>")
    breadcrumb = "".join(crumbs)

    dot_class, dot_label = _run_indicator()
    st.markdown(
        f"""
        <div class="masef-topbar">
          <div class="masef-brandgroup">
            <span class="masef-wordmark">MASEF</span>
            <span class="masef-tagline">multi-agent system evaluation framework</span>
          </div>
          <span class="masef-breadcrumb">{breadcrumb}</span>
          <span class="masef-runchip"><span class="masef-dot {dot_class}"></span>{dot_label}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="MASEF", layout="wide", initial_sidebar_state="collapsed")
    inject_theme()
    init_state()
    _topbar()
    _ROUTES[current_stage()]()


if __name__ == "__main__":
    main()
