"""Running stage: stream each layer's subprocess and record per-layer status."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from app.execution.command_builder import build_commands
from app.execution.runner import SubprocessRunner
from app.state import Stage, goto

_OUTPUT_ROOT = str(Path(__file__).resolve().parents[3] / "evaluation_output")


def _done_summary(run_status: dict) -> None:
    layers = run_status.get("layers", {})
    for layer_key, info in layers.items():
        if info.get("ok"):
            st.markdown(
                f"<span class='masef-status-ok'>● {layer_key}</span> "
                f"<span class='masef-mono'>rc={info.get('returncode')} · {info.get('lines')} lines</span>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<span class='masef-status-err'>✕ {layer_key}</span> "
                f"<span class='masef-mono'>rc={info.get('returncode')} · {info.get('lines')} lines</span>",
                unsafe_allow_html=True,
            )


def render() -> None:
    selection = st.session_state.get("selection")
    trace_path = st.session_state.get("trace_path")
    run_id = st.session_state.get("run_id")

    if not selection or not trace_path or not run_id:
        st.warning("Missing run configuration — go back to Configure.")
        if st.button("Back to configure"):
            goto(Stage.CONFIGURE)
            st.rerun()
        return

    run_dir = str(Path(_OUTPUT_ROOT) / run_id)

    st.markdown("## Running")
    st.caption(f"Run `{run_id}` → `{run_dir}`")

    run_status = st.session_state.get("run_status")
    if isinstance(run_status, dict) and run_status.get("done"):
        st.markdown("**Layer status**")
        _done_summary(run_status)
        st.divider()
        cols = st.columns([1, 1, 4])
        with cols[0]:
            if st.button("View results", type="primary"):
                st.session_state["run_dir"] = run_status.get("run_dir", run_dir)
                goto(Stage.RESULTS)
                st.rerun()
        with cols[1]:
            if st.button("Back to configure"):
                goto(Stage.CONFIGURE)
                st.rerun()
        return

    commands = build_commands(selection, trace_path, _OUTPUT_ROOT, run_id)
    statuses: dict = {}

    for layer_key, argv in commands:
        with st.status(f"Layer: {layer_key}", expanded=True) as status:
            runner = SubprocessRunner()
            lines: list[str] = []
            block = st.empty()
            for line in runner.stream(argv):
                lines.append(line)
                if len(lines) % 10 == 0:
                    block.code("\n".join(lines[-200:]))
            block.code("\n".join(lines[-200:]))
            rc = runner.returncode
            ok = rc == 0
            statuses[layer_key] = {"returncode": rc, "ok": ok, "lines": len(lines)}
            status.update(state="complete" if ok else "error")

    st.session_state["run_status"] = {
        "done": True,
        "layers": statuses,
        "run_dir": run_dir,
        "run_id": run_id,
    }
    st.session_state["run_dir"] = run_dir
    st.rerun()
