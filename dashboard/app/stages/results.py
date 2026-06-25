"""Results stage: parse-only readout of manifest and result JSONs."""

from __future__ import annotations

import streamlit as st

from app.results import ResultStore, result_label
from app.state import Stage, goto, reset


def render() -> None:
    run_dir = st.session_state.get("run_dir")
    if not run_dir:
        st.warning("No run directory — start a new run.")
        if st.button("Back to start"):
            reset()
            goto(Stage.UPLOAD)
            st.rerun()
        return

    store = ResultStore(run_dir)

    st.markdown("## Results")
    st.markdown(f"<span class='masef-mono'>{run_dir}</span>", unsafe_allow_html=True)

    if not store.exists():
        st.markdown(
            "<span class='masef-status-err'>Run directory not found — the run may have failed.</span>",
            unsafe_allow_html=True,
        )
        cols = st.columns([1, 1, 4])
        with cols[0]:
            if st.button("Back to running"):
                goto(Stage.RUNNING)
                st.rerun()
        with cols[1]:
            if st.button("Back to configure"):
                goto(Stage.CONFIGURE)
                st.rerun()
        return

    manifest = store.manifest()
    st.markdown("**Manifest**")
    if manifest:
        st.markdown(
            f"<span class='masef-mono'>example: {manifest.get('example_name', '—')} · "
            f"layers: {manifest.get('layers', '—')} · "
            f"updated: {manifest.get('updated_at', '—')}</span>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<span class='masef-status-warn'>No manifest.json — listing files directly.</span>",
            unsafe_allow_html=True,
        )

    st.markdown("**Loaded files**")
    files = store.available()
    if files:
        rows = [
            {
                "file": filename,
                "label": result_label(filename),
                "keys": ", ".join(store.top_level_keys(filename)[:8]),
            }
            for filename in files
        ]
        st.dataframe(rows, hide_index=True, use_container_width=True)
    else:
        st.markdown(
            "<span class='masef-status-warn'>No result JSONs found in the run directory.</span>",
            unsafe_allow_html=True,
        )

    st.info("Parse complete. Per-layer visualizations (charts, graph, scorecards) land next session.")

    st.divider()
    cols = st.columns([1, 1, 4])
    with cols[0]:
        if st.button("Back to configure"):
            goto(Stage.CONFIGURE)
            st.rerun()
    with cols[1]:
        if st.button("Start over"):
            reset()
            goto(Stage.UPLOAD)
            st.rerun()
