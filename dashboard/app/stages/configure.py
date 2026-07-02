"""Configure stage: layer/metric selection dashboard + command preview."""

from __future__ import annotations

import re
import time
from pathlib import Path

import streamlit as st

from app.components.chrome import hero
from app.components.primitives import section_gap, section_header
from app.components import icons
from app.config import LAYERS
from app.execution.command_builder import build_commands
from app.state import Stage, goto

_OUTPUT_ROOT = str(Path(__file__).resolve().parents[3] / "evaluation_output")

_LAYER_ICONS = {
    "agents": icons.LAYERS,
    "tools": icons.LINK,
    "artifact": icons.SHIELD,
    "performance": icons.CLOCK,
}

_LAYER_COLORS = {
    "agents": ("var(--accent-orange)", "var(--glow-orange)"),
    "tools": ("var(--accent-blue)", "var(--glow-blue)"),
    "artifact": ("var(--accent-green)", "var(--glow-green)"),
    "performance": ("var(--accent-amber)", "var(--glow-orange)"),
}


def _slug(name: str) -> str:
    stem = Path(name or "trace").stem
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return cleaned or "trace"


def _default_run_id(trace_name: str) -> str:
    return f"{_slug(trace_name)}_{int(time.time())}"


def _render_layer_card(layer, enabled: bool) -> None:
    """Render a styled layer card header."""
    color, glow = _LAYER_COLORS.get(layer.key, ("var(--accent-orange)", "var(--glow-orange)"))
    icon = _LAYER_ICONS.get(layer.key, icons.LAYERS)
    opacity = "1" if enabled else "0.4"

    st.markdown(
        f"""<div style="
            border: 1px solid {color if enabled else 'var(--border-hairline)'};
            border-radius: 6px;
            padding: 14px 16px;
            margin-bottom: 12px;
            background: {f'linear-gradient(135deg, {glow} 0%, transparent 60%)' if enabled else 'var(--bg-surface)'};
            opacity: {opacity};
            transition: all 0.2s;
        ">
            <div style="display:flex;align-items:center;gap:10px;">
                {icons.colored(icon, color if enabled else 'var(--text-faint)')}
                <span style="font-family:'IBM Plex Mono',monospace;font-size:14px;font-weight:600;color:{'var(--text-primary)' if enabled else 'var(--text-muted)'};">{layer.label}</span>
            </div>
            <div class="masef-caption" style="margin-top:6px;">{layer.description}</div>
        </div>""",
        unsafe_allow_html=True,
    )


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

    hero(
        "03 · Configure",
        "Evaluation setup",
        "Select layers and metrics for this run.",
    )

    # ── Row 1: Run metadata ──────────────────────────────────────────
    run_id = st.text_input(
        "Run ID",
        value=(
            st.session_state.get("run_id")
            or _default_run_id(st.session_state.get("trace_name", "trace"))
        ),
        help="Output directory name under evaluation_output/.",
    )

    section_gap(6)

    # ── Row 2: Layer cards in 2×2 grid ───────────────────────────────
    selection: dict = {}

    row1_col1, row1_col2 = st.columns(2, gap="medium")
    layer_columns = [row1_col1, row1_col2]

    if len(LAYERS) > 2:
        row2_col1, row2_col2 = st.columns(2, gap="medium")
        layer_columns.extend([row2_col1, row2_col2])

    for layer_idx, layer in enumerate(LAYERS):
        with layer_columns[layer_idx % len(layer_columns)]:
            enabled = st.checkbox(
                f"**{layer.label}**",
                value=layer.default_on,
                key=f"layer_{layer.key}",
            )

            layer_selection: dict = {"enabled": enabled}

            _render_layer_card(layer, enabled)

            if layer.metrics and enabled:
                for metric in layer.metrics:
                    locked = (
                        metric.requires is not None
                        and not supports.get(metric.requires, False)
                    )

                    if locked:
                        checked = False
                        disabled = True
                    else:
                        checked = True
                        disabled = False

                    checked = st.checkbox(
                        metric.label,
                        value=checked,
                        disabled=disabled,
                        key=f"metric_{layer.key}_{metric.key}",
                        help=metric.description or (
                            f"Requires: {metric.requires}" if locked else None
                        ),
                    )

                    if checked and not locked:
                        layer_selection.setdefault("metrics", []).append(metric.key)

            # Artifact-specific advanced options
            if layer.key == "artifact" and enabled:
                with st.expander("Advanced artifact options"):
                    layer_selection["no_llm_polish"] = st.checkbox(
                        "Deterministic mode (no LLM polish)",
                        value=False,
                        key="artifact_no_polish",
                    )
                    layer_selection["code_eval"] = st.checkbox(
                        "Enable code evaluation",
                        value=False,
                        key="artifact_code_eval",
                    )
                    if layer_selection["code_eval"]:
                        layer_selection["code_eval_mode"] = st.selectbox(
                            "Code eval mode",
                            ("judge", "tests", "full"),
                            key="artifact_code_eval_mode",
                        )
                        layer_selection["code_eval_benchmarks"] = st.checkbox(
                            "Include benchmarks (complexity, security)",
                            value=False,
                            key="artifact_benchmarks",
                        )

            selection[layer.key] = layer_selection

    st.session_state["selection"] = selection
    st.session_state["run_id"] = run_id

    # ── Row 3: Command preview (collapsed) ───────────────────────────
    section_gap(4)

    commands = build_commands(selection, trace_path, _OUTPUT_ROOT, run_id)

    with st.expander("Command preview"):
        if not commands:
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:var(--space-2);">{icons.colored(icons.WARNING, "var(--accent-amber)")}<span class="masef-body" style="color:var(--text-muted);">No layers selected. Enable at least one layer above.</span></div>',
                unsafe_allow_html=True,
            )
        else:
            for layer_key, argv in commands:
                st.code(f"# {layer_key}\n" + " ".join(argv), language="bash")

    # ── Row 4: Navigation ────────────────────────────────────────────
    section_gap(4)

    col_back, col_run, _ = st.columns([1, 1, 4])
    with col_back:
        if st.button("Back"):
            goto(Stage.VALIDATE)
            st.rerun()
    with col_run:
        if st.button("Run evaluation", type="primary", disabled=not commands):
            st.session_state["run_status"] = None
            goto(Stage.RUNNING)
            st.rerun()
