"""Home launcher — the application's root screen.

Two large cards let the user choose between the Evaluate and Analyze workflows.
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from app.components import icons
from app.components.primitives import section_gap
from app.state import Workflow, set_workflow


_OUTPUT_ROOT = Path(__file__).resolve().parents[3] / "evaluation_output"


def _recent_runs(limit: int = 3) -> list[dict]:
    """List the most recent evaluation runs by modified time."""
    if not _OUTPUT_ROOT.is_dir():
        return []
    runs = []
    for d in _OUTPUT_ROOT.iterdir():
        if not d.is_dir():
            continue
        manifest_path = d / "manifest.json"
        if not manifest_path.exists():
            subdirs = [s for s in d.iterdir() if s.is_dir() and (s / "manifest.json").exists()]
            if subdirs:
                manifest_path = subdirs[0] / "manifest.json"
            else:
                continue
        try:
            meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            meta = {}
        runs.append({
            "name": meta.get("example_name", d.name),
            "path": str(d),
            "updated": meta.get("updated_at", ""),
            "layers": meta.get("layers", []),
        })
    runs.sort(key=lambda r: r.get("updated", ""), reverse=True)
    return runs[:limit]


def render() -> None:
    st.markdown(
        '<div class="masef-hero" style="border-left-color:var(--accent-orange);text-align:center;padding:var(--space-8) var(--space-5);"><div class="masef-hero-kicker">Multi-Agent System Evaluation Framework</div><h2 class="masef-hero-title" style="margin-bottom:var(--space-2);">MASEF</h2><div class="masef-hero-sub" style="margin-inline:auto;">Evaluate, analyze and compare multi-agent execution traces.</div></div>',
        unsafe_allow_html=True,
    )

    section_gap(4)

    col1, col2 = st.columns(2, gap="medium")

    with col1:
        st.markdown(
            f'<div class="masef-card masef-card--raised" style="border-left:2px solid var(--accent-orange);min-height:160px;"><div style="display:flex;align-items:center;gap:var(--space-3);margin-bottom:var(--space-3);">{icons.colored(icons.PLAY, "var(--accent-orange)")}<span class="masef-title">Run New Evaluation</span></div><div class="masef-body" style="color:var(--text-muted);">Upload a trace and execute the full MASEF evaluation pipeline. Validate, configure layers and metrics, then run.</div></div>',
            unsafe_allow_html=True,
        )
        if st.button("Start evaluation", key="home_eval", type="primary", use_container_width=True):
            set_workflow(Workflow.EVALUATE)
            st.rerun()

    with col2:
        st.markdown(
            f'<div class="masef-card masef-card--raised" style="border-left:2px solid var(--accent-blue);min-height:160px;"><div style="display:flex;align-items:center;gap:var(--space-3);margin-bottom:var(--space-3);">{icons.colored(icons.CHART, "var(--accent-blue)")}<span class="masef-title">Explore Results</span></div><div class="masef-body" style="color:var(--text-muted);">Load previous evaluations, inspect metrics, compare runs, and export reports.</div></div>',
            unsafe_allow_html=True,
        )
        if st.button("Browse evaluations", key="home_analyze", use_container_width=True):
            set_workflow(Workflow.ANALYZE)
            st.rerun()

    # Recent runs shortcut
    recent = _recent_runs()
    if recent:
        section_gap(6)
        st.markdown(
            "<div class='masef-section' style='margin-bottom:var(--space-3);'>Recent evaluations</div>",
            unsafe_allow_html=True,
        )
        cols = st.columns(min(3, len(recent)))
        for idx, run in enumerate(recent):
            with cols[idx]:
                layers_str = ", ".join(run["layers"]) if run["layers"] else "—"
                st.markdown(
                    f'<div class="masef-card" style="cursor:default;"><div class="masef-mono" style="color:var(--text-primary);margin-bottom:var(--space-1);">{run["name"]}</div><div class="masef-caption">{layers_str}</div></div>',
                    unsafe_allow_html=True,
                )
                if st.button("Open", key=f"recent_{idx}", use_container_width=True):
                    from app.state import goto_analyze, AnalyzeStage
                    set_workflow(Workflow.ANALYZE)
                    st.session_state["analyze_run_dir"] = run["path"]
                    goto_analyze(AnalyzeStage.EXPLORE)
                    st.rerun()
