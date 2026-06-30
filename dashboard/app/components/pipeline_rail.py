"""Pipeline rail — the signature orange vertical connector between stages."""

from __future__ import annotations

from typing import Sequence

import streamlit as st


def render_rail(steps: Sequence[dict]) -> None:
    """Render the orange pipeline rail.

    Each step dict: {"label": str, "state": "idle"|"active"|"done"|"err", "meta": str}.
    """
    nodes_html = []
    for step in steps:
        state = step.get("state", "idle")
        label = step.get("label", "")
        meta = step.get("meta", "")
        meta_html = f"<span class='masef-rail-meta'>{meta}</span>" if meta else ""
        nodes_html.append(
            f"<div class='masef-rail-node {state}'>{label}{meta_html}</div>"
        )
    html = f"<div class='masef-rail'>{''.join(nodes_html)}</div>"
    st.markdown(html, unsafe_allow_html=True)
