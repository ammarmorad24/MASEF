"""Validate stage: L0 gate + capability readout + schema preview."""

from __future__ import annotations

import streamlit as st

from app.state import Stage, goto
from app.validation.capability import compute_capability
from app.validation.validator import validate_l0

_SUPPORT_LABELS = {
    "call_tree": "Call tree",
    "timeline_latency": "Timeline / latency",
    "reasoning_eval": "Reasoning eval",
    "tool_evaluation": "Tool-use evaluation",
    "communication_analysis": "Communication analysis",
    "cost_analysis": "Cost analysis",
    "ground_truth_comparison": "Ground-truth comparison",
}


def _schema_preview(trace: dict) -> None:
    st.markdown("**Schema preview**")
    rows = []
    for key, value in trace.items():
        type_name = type(value).__name__
        if isinstance(value, list):
            type_name = f"array[{len(value)}]"
        elif isinstance(value, dict):
            type_name = f"object[{len(value)} keys]"
        rows.append({"field": key, "type": type_name})
    st.dataframe(rows, hide_index=True, use_container_width=True)


def render() -> None:
    trace = st.session_state.get("trace_json")
    if trace is None:
        st.warning("No trace loaded — go back to Upload.")
        if st.button("Back to upload"):
            goto(Stage.UPLOAD)
            st.rerun()
        return

    from app.components.chrome import hero

    hero("02 · VALIDATE", "Schema validation", "Checking trace structure and capability levels.")
    validation = validate_l0(trace)
    st.session_state["validation"] = validation

    if not validation["valid"]:
        st.markdown(
            f"<span class='masef-status-err'>L0 failed — {len(validation['errors'])} error(s). Fix the trace and re-upload.</span>",
            unsafe_allow_html=True,
        )
        for error in validation["errors"]:
            st.markdown(f"- `{error['path']}` — {error['message']}")
        if st.button("Back to upload"):
            goto(Stage.UPLOAD)
            st.rerun()
        return

    capability = compute_capability(trace)
    st.session_state["capability"] = capability

    st.markdown(
        f"<span class='masef-status-ok'>L0 passed.</span> &nbsp; "
        f"<span class='masef-mono'>max level: <b>{capability['max_level']}</b> · "
        f"schema_version: {capability['schema_version'] or '—'}</span>",
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)
    with left:
        st.markdown("**Capabilities**")
        for key, label in _SUPPORT_LABELS.items():
            ok = capability["supports"].get(key, False)
            mark = "<span class='masef-status-ok'>●</span>" if ok else "<span class='masef-status-warn'>○</span>"
            suffix = "" if ok else " <span class='masef-status-warn'>(locked)</span>"
            st.markdown(f"{mark} {label}{suffix}", unsafe_allow_html=True)
    with right:
        _schema_preview(trace)

    if capability["warnings"]:
        st.markdown("**Warnings**")
        for warning in capability["warnings"]:
            st.markdown(f"<span class='masef-status-warn'>⚠ {warning}</span>", unsafe_allow_html=True)

    st.divider()
    cols = st.columns([1, 1, 4])
    with cols[0]:
        if st.button("Back"):
            goto(Stage.UPLOAD)
            st.rerun()
    with cols[1]:
        if st.button("Commit trace", type="primary"):
            goto(Stage.CONFIGURE)
            st.rerun()
