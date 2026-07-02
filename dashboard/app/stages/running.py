"""Running stage: real subprocess execution with live progress.

Falls back to simulation when MASEF_DASHBOARD_SIMULATE=1 is set.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import streamlit as st

from app.components.chrome import hero
from app.components.pipeline_rail import render_rail
from app.components.primitives import section_gap, render_empty
from app.components.pill import pill_html
from app.components import icons
from app.execution.command_builder import build_commands
from app.execution.runner import SubprocessRunner
from app.state import Stage, goto

_OUTPUT_ROOT = Path(__file__).resolve().parents[3] / "evaluation_output"

_LAYER_LABELS = {
    "agents": "Agents Layer",
    "tools": "Tools Layer",
    "artifact": "Artifact Layer",
    "performance": "Performance Layer",
}

_SIMULATE = os.environ.get("MASEF_DASHBOARD_SIMULATE", "") == "1"


def _rail_html(steps: list[dict]) -> str:
    nodes = []
    for step in steps:
        state = step.get("state", "idle")
        label = step.get("label", "")
        meta = step.get("meta", "")
        meta_html = f"<span class='masef-rail-meta'>{meta}</span>" if meta else ""
        nodes.append(f"<div class='masef-rail-node {state}'>{label}{meta_html}</div>")
    return f"<div class='masef-rail'>{''.join(nodes)}</div>"


def _done_summary(run_status: dict) -> None:
    layers = run_status.get("layers", {})
    for layer_key, info in layers.items():
        label = _LAYER_LABELS.get(layer_key, layer_key)
        if info.get("ok"):
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:var(--space-2);margin-bottom:var(--space-2);'>"
                f"{icons.colored(icons.CHECK, 'var(--accent-green)')}"
                f"<span class='masef-mono' style='color:var(--text-primary);'>{label}</span>"
                f"<span class='masef-caption'>rc={info.get('returncode')} · {info.get('lines')} lines</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:var(--space-2);margin-bottom:var(--space-2);'>"
                f"{icons.colored(icons.X_MARK, 'var(--accent-red)')}"
                f"<span class='masef-mono' style='color:var(--accent-red);'>{label}</span>"
                f"<span class='masef-caption'>rc={info.get('returncode')} · {info.get('lines')} lines</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            if info.get("error_lines"):
                with st.expander(f"Error output ({label})"):
                    st.code("\n".join(info["error_lines"][-30:]), language="text")


def render() -> None:
    selection = st.session_state.get("selection")
    trace = st.session_state.get("trace_json")
    trace_path = st.session_state.get("trace_path")
    run_id = st.session_state.get("run_id")

    if not selection or trace is None or not run_id:
        st.warning("Missing run configuration — go back to Configure.")
        if st.button("Back to configure"):
            goto(Stage.CONFIGURE)
            st.rerun()
        return

    hero("04 · Running", "Evaluation pipeline", f"Run: {run_id}")

    # ── Already done? Show summary ─────────────────────────────────
    run_status = st.session_state.get("run_status")
    if isinstance(run_status, dict) and run_status.get("done"):
        _done_summary(run_status)

        section_gap(3)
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

        section_gap(4)
        col_results, col_back, _ = st.columns([1, 1, 4])
        with col_results:
            if st.button("View results", type="primary"):
                st.session_state["run_dir"] = run_status.get("run_dir", "")
                goto(Stage.RESULTS)
                st.rerun()
        with col_back:
            if st.button("Back to configure"):
                goto(Stage.CONFIGURE)
                st.rerun()
        return

    # ── Simulation fallback ────────────────────────────────────────
    if _SIMULATE:
        _run_simulated(selection, trace, run_id)
        return

    # ── Real execution ─────────────────────────────────────────────
    if not trace_path:
        st.error("No trace file path — go back to Upload.")
        return

    output_root = str(_OUTPUT_ROOT)
    commands = build_commands(selection, trace_path, output_root, run_id)

    if not commands:
        render_empty(
            "No layers selected",
            "Go back to Configure and enable at least one layer.",
            icon=icons.WARNING,
        )
        return

    ordered_keys = [layer_key for layer_key, _ in commands]
    command_map = {layer_key: argv for layer_key, argv in commands}

    statuses: dict = {}
    runner = SubprocessRunner()

    # Pipeline rail
    rail_placeholder = st.empty()
    rail_steps = [
        {"label": _LAYER_LABELS.get(k, k), "state": "idle", "meta": ""}
        for k in ordered_keys
    ]
    rail_placeholder.markdown(_rail_html(rail_steps), unsafe_allow_html=True)

    section_gap(3)

    # Progress area
    progress_label = st.empty()
    log_block = st.empty()
    progress_bar = st.progress(0)

    for layer_index, layer_key in enumerate(ordered_keys):
        argv = command_map[layer_key]
        label = _LAYER_LABELS.get(layer_key, layer_key)

        rail_steps[layer_index]["state"] = "active"
        rail_steps[layer_index]["meta"] = "running..."
        rail_placeholder.markdown(_rail_html(rail_steps), unsafe_allow_html=True)

        progress_label.markdown(
            f"<div style='display:flex;align-items:center;gap:var(--space-2);'>"
            f"{icons.colored(icons.CLOCK, 'var(--accent-orange)')}"
            f"<span class='masef-mono' style='color:var(--accent-orange);'>"
            f"{label} ({layer_index + 1}/{len(ordered_keys)})</span></div>",
            unsafe_allow_html=True,
        )

        lines_collected: list[str] = []
        error_lines: list[str] = []
        for line in runner.stream(argv):
            lines_collected.append(line)
            tail = "\n".join(lines_collected[-20:])
            log_block.code(tail, language="text")

            frac = (layer_index + len(lines_collected) / max(len(lines_collected) + 10, 50)) / len(ordered_keys)
            progress_bar.progress(min(frac, 0.99))

            lower = line.lower()
            if "error" in lower or "traceback" in lower or "failed" in lower:
                error_lines.append(line)

        rc = runner.returncode or 0
        ok = rc == 0

        statuses[layer_key] = {
            "ok": ok,
            "lines": len(lines_collected),
            "returncode": rc,
            "error_lines": error_lines if not ok else [],
        }

        rail_steps[layer_index]["state"] = "done" if ok else "err"
        rail_steps[layer_index]["meta"] = f"{len(lines_collected)} lines"
        rail_placeholder.markdown(_rail_html(rail_steps), unsafe_allow_html=True)

    progress_bar.progress(1.0)
    progress_label.empty()
    log_block.empty()

    run_dir = str(_OUTPUT_ROOT / run_id)
    st.session_state["run_status"] = {
        "done": True,
        "layers": statuses,
        "run_dir": run_dir,
        "run_id": run_id,
    }
    st.session_state["run_dir"] = run_dir
    st.rerun()


def _run_simulated(selection: dict, trace: dict, run_id: str) -> None:
    """Legacy simulation path — kept for demos where the backend isn't set up."""
    from app.execution.simulator import match_output_dir, simulate_layer

    output_dir = match_output_dir(trace, str(_OUTPUT_ROOT))
    if output_dir is None:
        render_empty(
            "No matching evaluation output",
            "Could not match this trace to any pre-computed results. "
            "Unset MASEF_DASHBOARD_SIMULATE to run real evaluation.",
            icon=icons.WARNING,
        )
        return

    selected_layers = [
        key for key, sel in selection.items()
        if isinstance(sel, dict) and sel.get("enabled")
    ]
    ordered = [l for l in ["agents", "tools", "artifact", "performance"] if l in selected_layers]
    if not ordered:
        return

    statuses: dict = {}
    rail_placeholder = st.empty()
    rail_steps = [
        {"label": _LAYER_LABELS.get(l, l), "state": "idle", "meta": ""}
        for l in ordered
    ]
    rail_placeholder.markdown(_rail_html(rail_steps), unsafe_allow_html=True)

    section_gap(3)

    for layer_index, layer_key in enumerate(ordered):
        rail_steps[layer_index]["state"] = "active"
        rail_steps[layer_index]["meta"] = "evaluating..."
        rail_placeholder.markdown(_rail_html(rail_steps), unsafe_allow_html=True)

        log_block = st.empty()
        progress = st.progress(0)
        result = simulate_layer(layer_key, output_dir, log_block, progress)
        statuses[layer_key] = result

        rail_steps[layer_index]["state"] = "done" if result["ok"] else "err"
        rail_steps[layer_index]["meta"] = f"{result['lines']} lines"
        rail_placeholder.markdown(_rail_html(rail_steps), unsafe_allow_html=True)

        if layer_index < len(ordered) - 1:
            time.sleep(0.4)

    st.session_state["run_status"] = {
        "done": True,
        "layers": statuses,
        "run_dir": str(output_dir),
        "run_id": run_id,
    }
    st.session_state["run_dir"] = str(output_dir)
    st.rerun()
