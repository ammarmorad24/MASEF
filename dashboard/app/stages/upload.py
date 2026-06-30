"""Upload stage: pre-upload reference card + trace dropzone."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import streamlit as st

from app.state import Stage, goto

_MINIMAL_EXAMPLE = {
    "schema_version": "1.0",
    "agents_registry": {"agents": [{"agent_name": "orchestrator"}]},
    "sessions": [
        {
            "session_id": "s1",
            "spans": [{"name": "root", "span_id": "abc123", "parent_span_id": None}],
        }
    ],
}


def _reference_card() -> None:
    st.markdown("#### Bring a MASEF trace")
    st.caption("A trace is a static system description (agents, tools, graph) plus one or more runtime sessions.")
    left, right = st.columns(2)
    with left:
        st.markdown("**Required top-level keys**")
        st.markdown(
            "- `agents_registry` — every agent that exists\n"
            "- `sessions[]` — one per run, holds the spans\n\n"
            "**Optional**: `tools_registry`, `communication_graph`, `schema_version`, `metadata`"
        )
        st.markdown("**Validation levels**")
        st.markdown(
            "- **L0** structural — accepted\n"
            "- **L1** execution — call tree, latency\n"
            "- **L2** eval-ready — reasoning, tool-use\n"
            "- **L3** research-grade — coalition, cost, references"
        )
    with right:
        st.markdown("**Minimal valid example**")
        st.code(json.dumps(_MINIMAL_EXAMPLE, indent=2), language="json")


def render() -> None:
    from app.components.chrome import hero

    hero("01 · UPLOAD", "Bring a trace", "Drop a MASEF trace JSON to begin evaluation.")
    _reference_card()
    st.divider()

    uploaded = st.file_uploader("Drop a trace .json", type=["json"], key="trace_uploader")
    if uploaded is None:
        st.info("No trace loaded yet — drop a `.json` to begin.")
        return

    raw = uploaded.getvalue()
    try:
        trace = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as error:
        st.markdown(
            f"<span class='masef-status-err'>File is not valid JSON (line {error.lineno}, column {error.colno}): {error.msg}.</span>",
            unsafe_allow_html=True,
        )
        return
    except UnicodeDecodeError:
        st.markdown(
            "<span class='masef-status-err'>File is not UTF-8 text — expected a JSON trace.</span>",
            unsafe_allow_html=True,
        )
        return

    tmp_dir = Path(tempfile.gettempdir()) / "masef_uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    trace_path = tmp_dir / uploaded.name
    trace_path.write_bytes(raw)

    st.session_state["trace_json"] = trace
    st.session_state["trace_name"] = uploaded.name
    st.session_state["trace_path"] = str(trace_path)
    st.markdown(
        f"<span class='masef-status-ok'>Parsed {uploaded.name} — {len(raw):,} bytes.</span>",
        unsafe_allow_html=True,
    )

    if st.button("Validate trace", type="primary"):
        goto(Stage.VALIDATE)
        st.rerun()
