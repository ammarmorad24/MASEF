"""Running stage: simulated layered evaluation with interactive progress."""

from __future__ import annotations

import time
from pathlib import Path

import streamlit as st

from app.components.chrome import hero
from app.components.pipeline_rail import render_rail
from app.execution.simulator import available_layers, match_output_dir, simulate_layer
from app.state import Stage, goto

_OUTPUT_ROOT = Path(__file__).resolve().parents[3] / "evaluation_output"

# Ordered layer labels for the pipeline rail
_LAYER_LABELS = {
    "agents": "Agents Layer",
    "tools": "Tools Layer",
    "artifact": "Artifact Layer",
    "performance": "Performance Layer",
}


def _done_summary(run_status: dict) -> None:
    """Show a summary of completed layers with status indicators."""
    layers = run_status.get("layers", {})
    for layer_key, info in layers.items():
        label = _LAYER_LABELS.get(layer_key, layer_key)
        if info.get("ok"):
            st.markdown(
                f"<span class='masef-status-ok'>● {label}</span> "
                f"<span class='masef-mono'>rc={info.get('returncode')} · {info.get('lines')} lines</span>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<span class='masef-status-err'>✕ {label}</span> "
                f"<span class='masef-mono'>rc={info.get('returncode')} · {info.get('lines')} lines</span>",
                unsafe_allow_html=True,
            )


def render() -> None:
    selection = st.session_state.get("selection")
    trace = st.session_state.get("trace_json")
    run_id = st.session_state.get("run_id")

    if not selection or trace is None or not run_id:
        st.warning("Missing run configuration — go back to Configure.")
        if st.button("Back to configure"):
            goto(Stage.CONFIGURE)
            st.rerun()
        return

    hero("04 · RUNNING", "Evaluation Pipeline", f"Run {run_id}")

    # ── Already done? Show summary ──────────────────────────────────────
    run_status = st.session_state.get("run_status")
    if isinstance(run_status, dict) and run_status.get("done"):
        st.markdown("**Layer status**")
        _done_summary(run_status)

        # Show the final pipeline rail (all done)
        layers_status = run_status.get("layers", {})
        rail_steps = [
            {
                "label": _LAYER_LABELS.get(k, k),
                "state": "done" if v.get("ok") else "err",
                "meta": f"{v.get('lines', 0)} lines",
            }
            for k, v in layers_status.items()
        ]
        render_rail(rail_steps)

        st.divider()
        cols = st.columns([1, 1, 4])
        with cols[0]:
            if st.button("View results", type="primary"):
                st.session_state["run_dir"] = run_status.get("run_dir", "")
                goto(Stage.RESULTS)
                st.rerun()
        with cols[1]:
            if st.button("Back to configure"):
                goto(Stage.CONFIGURE)
                st.rerun()
        return

    # ── Match trace → pre-computed output ───────────────────────────────
    output_dir = match_output_dir(trace, str(_OUTPUT_ROOT))
    if output_dir is None:
        st.markdown(
            "<span class='masef-status-err'>"
            "Could not match this trace to any pre-computed evaluation output. "
            "Check that evaluation_output/ contains results for this trace."
            "</span>",
            unsafe_allow_html=True,
        )
        if st.button("Back to configure"):
            goto(Stage.CONFIGURE)
            st.rerun()
        return

    # ── Determine which layers to simulate ──────────────────────────────
    selected_layers = [
        key
        for key, sel in selection.items()
        if isinstance(sel, dict) and sel.get("enabled")
    ]
    # Order them consistently
    ordered = [l for l in ["agents", "tools", "artifact", "performance"] if l in selected_layers]
    if not ordered:
        st.markdown(
            "<span class='masef-status-warn'>No layers selected — go back and enable at least one.</span>",
            unsafe_allow_html=True,
        )
        return

    # ── Run the simulation ──────────────────────────────────────────────
    statuses: dict = {}

    # Initial rail — all idle
    rail_placeholder = st.empty()
    rail_steps = [
        {"label": _LAYER_LABELS.get(l, l), "state": "idle", "meta": ""}
        for l in ordered
    ]
    rail_placeholder.markdown(
        _rail_html(rail_steps), unsafe_allow_html=True
    )

    st.markdown("")  # spacer

    for layer_index, layer_key in enumerate(ordered):
        # Update rail: current layer → active
        rail_steps[layer_index]["state"] = "active"
        rail_steps[layer_index]["meta"] = "evaluating…"
        rail_placeholder.markdown(
            _rail_html(rail_steps), unsafe_allow_html=True
        )

        label = _LAYER_LABELS.get(layer_key, layer_key)
        with st.status(f"⏱ {label}", expanded=True) as status_widget:
            log_block = st.empty()
            progress = st.progress(0)
            result = simulate_layer(layer_key, output_dir, log_block, progress)
            statuses[layer_key] = result

            if result["ok"]:
                status_widget.update(label=f"✓ {label}", state="complete")
            else:
                status_widget.update(label=f"✕ {label}", state="error")

        # Update rail: current layer → done
        rail_steps[layer_index]["state"] = "done" if result["ok"] else "err"
        rail_steps[layer_index]["meta"] = f"{result['lines']} lines"
        rail_placeholder.markdown(
            _rail_html(rail_steps), unsafe_allow_html=True
        )

        # Inter-layer pause for dramatic effect
        if layer_index < len(ordered) - 1:
            time.sleep(0.6)

    # ── Store results and auto-advance ──────────────────────────────────
    st.session_state["run_status"] = {
        "done": True,
        "layers": statuses,
        "run_dir": str(output_dir),
        "run_id": run_id,
    }
    st.session_state["run_dir"] = str(output_dir)
    st.rerun()


def _rail_html(steps: list[dict]) -> str:
    """Build pipeline rail HTML directly (avoids nested st.markdown issues during simulation)."""
    nodes = []
    for step in steps:
        state = step.get("state", "idle")
        label = step.get("label", "")
        meta = step.get("meta", "")
        meta_html = f"<span class='masef-rail-meta'>{meta}</span>" if meta else ""
        nodes.append(f"<div class='masef-rail-node {state}'>{label}{meta_html}</div>")
    return f"<div class='masef-rail'>{''.join(nodes)}</div>"
