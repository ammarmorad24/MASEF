"""Results Explorer: browse a loaded evaluation's data.

Reuses the same tab renderers as the post-run Results stage so any visual
improvement in one appears in the other.  The chrome around the tabs is
Explorer-specific: sticky run switcher, search placeholder, export.
"""

from __future__ import annotations

import streamlit as st

from app.components.chrome import hero
from app.components.export_tags import render_export_tags
from app.components.primitives import section_gap, section_header, render_empty
from app.components import icons
from app.results import ResultStore
from app.state import AnalyzeStage, goto_analyze
from app.stages.results import (
    _tab_overview,
    _tab_performance,
    _tab_artifact,
    _tab_tools,
    _tab_agents,
)


def render() -> None:
    st.session_state.pop("_analyze_batch_dir", None)

    run_dir = st.session_state.get("analyze_run_dir")
    if run_dir != st.session_state.get("_masef_pdf_run"):
        st.session_state.pop("_masef_pdf_data", None)
        st.session_state["_masef_pdf_run"] = run_dir

    if not run_dir:
        render_empty(
            "No evaluation loaded",
            "Go back and select an evaluation to explore.",
            icon=icons.FOLDER,
        )
        if st.button("Back to load"):
            goto_analyze(AnalyzeStage.LOAD)
            st.rerun()
        return

    store = ResultStore(run_dir)

    if not store.exists():
        render_empty(
            "Run directory not found",
            f"The directory {run_dir} no longer exists.",
            icon=icons.WARNING,
        )
        if st.button("Back to load"):
            goto_analyze(AnalyzeStage.LOAD)
            st.rerun()
        return

    manifest = store.manifest()
    example_name = manifest.get("example_name", "") if manifest else ""

    hero("EXPLORE", "Results Explorer", example_name or run_dir.split("/")[-1])

    section_gap(9)

    # ── Sticky run info + switcher ────────────────────────────────────
    col_info, col_switch = st.columns([5, 1])
    with col_info:
        layers_str = ", ".join(manifest.get("layers", [])) if manifest else "—"
        updated = (manifest.get("updated_at") or "")[:19] if manifest else ""
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:var(--space-3);flex-wrap:wrap;"><span class="masef-mono" style="color:var(--text-primary);">{example_name or chr(8212)}</span><span class="masef-caption">{layers_str}</span><span class="masef-caption">{updated}</span></div>',
            unsafe_allow_html=True,
        )
    with col_switch:
        if st.button("Switch run", use_container_width=True):
            st.session_state["analyze_run_dir"] = None
            goto_analyze(AnalyzeStage.LOAD)
            st.rerun()

    section_gap(10)

    # ── Tab bar (same tabs as post-run Results) ──────────────────────
    tab_overview, tab_perf, tab_artifact, tab_tools, tab_agents = st.tabs([
        "OVERVIEW", "PERFORMANCE", "ARTIFACT", "TOOLS", "AGENTS",
    ])

    with tab_overview:
        _tab_overview(store)

    with tab_perf:
        _tab_performance(store)

    with tab_artifact:
        _tab_artifact(store)

    with tab_tools:
        _tab_tools(store)

    with tab_agents:
        _tab_agents(store)

    # ── Export ────────────────────────────────────────────────────────
    section_gap(5)
    render_export_tags(store)

    section_gap(4)
    if st.button("Back to evaluations"):
        st.session_state["analyze_run_dir"] = None
        goto_analyze(AnalyzeStage.LOAD)
        st.rerun()
