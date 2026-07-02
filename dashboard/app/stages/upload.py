"""Upload stage: trace dropzone as primary action, reference card as secondary."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import streamlit as st

from app.components.chrome import hero
from app.components.primitives import section_gap
from app.components import icons
from app.components.pill import pill_html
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


def render() -> None:
    hero("01 · Upload", "Bring a trace", "Drop a MASEF trace JSON to begin evaluation.")

    # ── Dropzone (primary action) ────────────────────────────────────
    uploaded = st.file_uploader(
        "Drop a trace .json here or click to browse",
        type=["json"],
        key="trace_uploader",
        help="A MASEF trace JSON file containing agents_registry and sessions.",
    )

    if uploaded is None:
        st.markdown(
            f'<div class="masef-card" style="text-align:center;padding:var(--space-6);color:var(--text-muted);">{icons.colored(icons.UPLOAD, "var(--text-faint)")}<div style="margin-top:var(--space-2);font-size:13px;">No trace loaded yet. Drop a <code>.json</code> file above to begin.</div></div>',
            unsafe_allow_html=True,
        )
    else:
        raw = uploaded.getvalue()
        try:
            trace = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as error:
            st.markdown(
                f'<div class="masef-card" style="border-left:2px solid var(--accent-red);"><div style="display:flex;align-items:center;gap:var(--space-2);">{icons.colored(icons.X_MARK, "var(--accent-red)")}<span class="masef-title" style="font-size:14px;color:var(--accent-red);">Invalid JSON</span></div><div class="masef-body" style="color:var(--text-muted);margin-top:var(--space-2);">Line {error.lineno}, column {error.colno}: {error.msg}</div></div>',
                unsafe_allow_html=True,
            )
            return
        except UnicodeDecodeError:
            st.markdown(
                f'<div class="masef-card" style="border-left:2px solid var(--accent-red);"><div style="display:flex;align-items:center;gap:var(--space-2);">{icons.colored(icons.X_MARK, "var(--accent-red)")}<span class="masef-title" style="font-size:14px;color:var(--accent-red);">Encoding error</span></div><div class="masef-body" style="color:var(--text-muted);margin-top:var(--space-2);">File is not UTF-8 text. Expected a JSON trace file.</div></div>',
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

        n_sessions = len(trace.get("sessions", []))
        n_agents = len(trace.get("agents_registry", {}).get("agents", []))
        size_kb = len(raw) / 1024

        st.markdown(
            f'<div class="masef-card" style="border-left:2px solid var(--accent-green);"><div style="display:flex;align-items:center;gap:var(--space-2);margin-bottom:var(--space-2);">{icons.colored(icons.CHECK, "var(--accent-green)")}<span class="masef-title" style="font-size:14px;">Trace loaded</span>{pill_html(f"{size_kb:.0f} KB", "neutral")}</div><div class="masef-mono" style="color:var(--text-muted);font-size:12px;">{uploaded.name} — {n_agents} agent{"s" if n_agents != 1 else ""}, {n_sessions} session{"s" if n_sessions != 1 else ""}</div></div>',
            unsafe_allow_html=True,
        )

        section_gap(3)

        if st.button("Validate trace", type="primary", use_container_width=True):
            goto(Stage.VALIDATE)
            st.rerun()

    # ── Reference card (collapsed) ───────────────────────────────────
    section_gap(4)

    with st.expander("What's a trace? See required schema"):
        left, right = st.columns(2)
        with left:
            st.markdown(
                "**Required top-level keys**\n\n"
                "- `agents_registry` — every agent that exists\n"
                "- `sessions[]` — one per run, holds the spans\n\n"
                "**Optional**: `tools_registry`, `communication_graph`, "
                "`schema_version`, `metadata`"
            )
            st.markdown(
                "**Validation levels**\n\n"
                "- **L0** structural — accepted\n"
                "- **L1** execution — call tree, latency\n"
                "- **L2** eval-ready — reasoning, tool-use\n"
                "- **L3** research-grade — coalition, cost, references"
            )
        with right:
            st.markdown("**Minimal valid example**")
            st.code(json.dumps(_MINIMAL_EXAMPLE, indent=2), language="json")
