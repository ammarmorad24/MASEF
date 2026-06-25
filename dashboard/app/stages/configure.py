"""Configure stage: layer/metric checklists + argv preview."""

from __future__ import annotations

import re
import time
from pathlib import Path

import streamlit as st

from app.config import LAYERS
from app.execution.command_builder import build_commands
from app.state import Stage, goto

_OUTPUT_ROOT = str(Path(__file__).resolve().parents[3] / "evaluation_output")


def _slug(name: str) -> str:
    stem = Path(name or "trace").stem
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return cleaned or "trace"


def _default_run_id(trace_name: str) -> str:
    return f"{_slug(trace_name)}_{int(time.time())}"


def render() -> None:
    trace = st.session_state.get("trace_json")
    capability = st.session_state.get("capability") or {}
    supports = capability.get("supports", {})
    trace_path = st.session_state.get("trace_path")

    if trace is None or not trace_path:
        st.warning("No committed trace — go back to Upload.")
        if st.button("Back to upload"):
            goto(Stage.UPLOAD)
            st.rerun()
        return

    st.markdown("## Configure")
    st.caption("Pick layers and metrics before the run — one pass, no wasted compute. Unsupported metrics are locked by the trace's capability level.")

    run_id = st.text_input(
        "Run ID (output dir name under evaluation_output/)",
        value=st.session_state.get("run_id") or _default_run_id(st.session_state.get("trace_name", "trace")),
    )

    selection: dict = {}
    for layer in LAYERS:
        with st.container(border=True):
            enabled = st.checkbox(f"**{layer.label}**", value=layer.default_on, key=f"layer_{layer.key}")
            layer_selection: dict = {"enabled": enabled}

            if layer.metrics:
                chosen = []
                cols = st.columns(2)
                for index, metric in enumerate(layer.metrics):
                    locked = metric.requires is not None and not supports.get(metric.requires, False)
                    with cols[index % 2]:
                        checked = st.checkbox(
                            metric.label + (" 🔒" if locked else ""),
                            value=not locked,
                            disabled=locked or not enabled,
                            key=f"metric_{layer.key}_{metric.key}",
                            help=None if not locked else f"Needs: {metric.requires}",
                        )
                    if checked and not locked:
                        chosen.append(metric.key)
                layer_selection["metrics"] = chosen

            if layer.key == "artifact":
                layer_selection["artifact_step"] = st.selectbox(
                    "Artifact step",
                    ("all", "parse", "facts", "polish", "tool_opp", "format_compliance", "scores", "code_eval"),
                    disabled=not enabled,
                    key="artifact_step",
                )
                layer_selection["no_llm_polish"] = st.checkbox(
                    "No LLM polish (deterministic)", value=False, disabled=not enabled, key="artifact_no_polish"
                )
                layer_selection["code_eval"] = st.checkbox(
                    "Code Evaluation", value=False, disabled=not enabled, key="artifact_code_eval"
                )

            selection[layer.key] = layer_selection

    st.session_state["selection"] = selection
    st.session_state["run_id"] = run_id

    commands = build_commands(selection, trace_path, _OUTPUT_ROOT, run_id)
    st.markdown("**Command preview**")
    if not commands:
        st.markdown("<span class='masef-status-warn'>No layers selected — enable at least one.</span>", unsafe_allow_html=True)
    else:
        for layer_key, argv in commands:
            st.code(f"# {layer_key}\n" + " ".join(argv), language="bash")

    st.divider()
    cols = st.columns([1, 1, 4])
    with cols[0]:
        if st.button("Back"):
            goto(Stage.VALIDATE)
            st.rerun()
    with cols[1]:
        if st.button("Run", type="primary", disabled=not commands):
            st.session_state["run_status"] = None
            goto(Stage.RUNNING)
            st.rerun()
