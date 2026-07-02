"""Validate stage: L0 gate, capability grid, schema preview."""

from __future__ import annotations

import streamlit as st

from app.components.chrome import hero
from app.components.primitives import section_gap
from app.components.pill import pill_html
from app.components import icons
from app.state import Stage, goto
from app.validation.capability import compute_capability
from app.validation.validator import validate_l0

_CAPABILITY_INFO = {
    "call_tree": {
        "label": "Call tree",
        "desc": "Span parent/child relationships with timestamps.",
        "icon": icons.LAYERS,
    },
    "timeline_latency": {
        "label": "Timeline / latency",
        "desc": "Start/end times on all spans for latency computation.",
        "icon": icons.CLOCK,
    },
    "reasoning_eval": {
        "label": "Reasoning eval",
        "desc": "Input/output values for ROSCOE and artifact scoring.",
        "icon": icons.INFO,
    },
    "tool_evaluation": {
        "label": "Tool-use evaluation",
        "desc": "Tool registry with invocation records.",
        "icon": icons.LINK,
    },
    "communication_analysis": {
        "label": "Communication analysis",
        "desc": "Graph edges with traversal data for coalition/influence metrics.",
        "icon": icons.CHART,
    },
    "cost_analysis": {
        "label": "Cost analysis",
        "desc": "LLM token counts for cost and throughput analysis.",
        "icon": icons.SHIELD,
    },
    "ground_truth_comparison": {
        "label": "Ground truth",
        "desc": "Reference answers for accuracy comparison.",
        "icon": icons.CHECK,
    },
}

_LEVEL_DESCRIPTIONS = {
    "L0": "Schema valid",
    "L1": "Execution traces",
    "L2": "Evaluation ready",
    "L3": "Full MAS analysis",
}


def render() -> None:
    trace = st.session_state.get("trace_json")
    if trace is None:
        st.warning("No trace loaded — go back to Upload.")
        if st.button("Back to upload"):
            goto(Stage.UPLOAD)
            st.rerun()
        return

    hero("02 · Validate", "Schema validation", "Checking trace structure and capability levels.")

    validation = validate_l0(trace)
    st.session_state["validation"] = validation

    # ── Row 1: Validation summary strip ──────────────────────────────
    if not validation["valid"]:
        n_errors = len(validation["errors"])
        st.markdown(
            f'<div class="masef-card" style="border-left:2px solid var(--accent-red);"><div style="display:flex;align-items:center;gap:var(--space-3);flex-wrap:wrap;"><div style="display:flex;align-items:center;gap:var(--space-2);">{icons.colored(icons.X_MARK, "var(--accent-red)")}<span class="masef-title" style="font-size:14px;color:var(--accent-red);">L0 validation failed</span></div>{pill_html(f"{n_errors} error{chr(115) if n_errors != 1 else str()}", "err")}</div><div class="masef-body" style="color:var(--text-muted);margin-top:var(--space-2);">Fix the trace and re-upload.</div></div>',
            unsafe_allow_html=True,
        )
        section_gap(2)
        with st.expander(f"Show {n_errors} error{'s' if n_errors != 1 else ''}", expanded=True):
            for error in validation["errors"]:
                st.markdown(f"- `{error['path']}` — {error['message']}")
        section_gap(3)
        if st.button("Back to upload"):
            goto(Stage.UPLOAD)
            st.rerun()
        return

    capability = compute_capability(trace)
    st.session_state["capability"] = capability

    max_level = capability["max_level"]
    level_desc = _LEVEL_DESCRIPTIONS.get(max_level, "")
    n_supported = sum(1 for v in capability["supports"].values() if v)
    n_total = len(capability["supports"])
    n_warnings = len(capability.get("warnings", []))

    # Summary card
    warning_pill = ""
    if n_warnings:
        warning_pill = pill_html(f'{n_warnings} warning{"s" if n_warnings != 1 else ""}', 'warn')

    st.markdown(
        f'<div class="masef-card" style="border-left:2px solid var(--accent-green);"><div style="display:flex;align-items:center;gap:var(--space-3);flex-wrap:wrap;"><div style="display:flex;align-items:center;gap:var(--space-2);">{icons.colored(icons.CHECK, "var(--accent-green)")}<span class="masef-title" style="font-size:14px;">L0 schema valid</span></div>{pill_html(max_level, "info", large=True)}{pill_html(level_desc, "neutral")}{pill_html(f"{n_supported}/{n_total} capabilities", "ok")}{warning_pill}</div><div class="masef-mono" style="color:var(--text-muted);font-size:12px;margin-top:var(--space-2);">schema_version: {capability["schema_version"] or chr(8212)}</div></div>',
        unsafe_allow_html=True,
    )

    # ── Row 2: Capability grid ───────────────────────────────────────
    section_gap(5)

    cols = st.columns(4)
    for idx, (key, info) in enumerate(_CAPABILITY_INFO.items()):
        ok = capability["supports"].get(key, False)
        with cols[idx % 4]:
            if ok:
                border_color = "var(--accent-green)"
                badge = pill_html("Supported", "ok")
                icon_color = "var(--accent-green)"
                opacity = "1"
            else:
                border_color = "var(--border-hairline)"
                badge = pill_html("Missing", "neutral")
                icon_color = "var(--text-faint)"
                opacity = "0.6"

            st.markdown(
                f'<div class="masef-card" style="border-left:2px solid {border_color};opacity:{opacity};margin-bottom:var(--space-3);"><div style="display:flex;align-items:center;gap:var(--space-2);margin-bottom:var(--space-2);">{icons.colored(info["icon"], icon_color)}<span class="masef-mono" style="font-size:12px;color:var(--text-primary);">{info["label"]}</span></div><div class="masef-caption" style="margin-bottom:var(--space-2);">{info["desc"]}</div>{badge}</div>',
                unsafe_allow_html=True,
            )

    # ── Row 3: Warnings + Advanced ───────────────────────────────────
    if n_warnings:
        section_gap(3)
        with st.expander(f"Warnings ({n_warnings})"):
            for warning in capability["warnings"]:
                st.markdown(
                    f"<div style='display:flex;align-items:center;gap:var(--space-2);margin-bottom:var(--space-2);'>"
                    f"{icons.colored(icons.WARNING, 'var(--accent-amber)')}"
                    f"<span class='masef-body' style='color:var(--text-muted);'>{warning}</span></div>",
                    unsafe_allow_html=True,
                )

    with st.expander("Schema preview"):
        rows = []
        for key, value in trace.items():
            type_name = type(value).__name__
            if isinstance(value, list):
                type_name = f"array[{len(value)}]"
            elif isinstance(value, dict):
                type_name = f"object[{len(value)} keys]"
            rows.append({"field": key, "type": type_name})
        st.dataframe(rows, hide_index=True, use_container_width=True)

    # ── Row 4: Navigation ────────────────────────────────────────────
    section_gap(4)

    col_back, col_next, _ = st.columns([1, 1, 4])
    with col_back:
        if st.button("Back"):
            goto(Stage.UPLOAD)
            st.rerun()
    with col_next:
        if st.button("Continue to configure", type="primary"):
            goto(Stage.CONFIGURE)
            st.rerun()
