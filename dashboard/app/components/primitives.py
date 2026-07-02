"""Primitive layout helpers for the MASEF dashboard.

These replace ad-hoc ``st.markdown("")`` spacers and ``st.markdown("**...**")``
section headers with consistent, token-based primitives.
"""

from __future__ import annotations

import streamlit as st

from app.components import icons


def section_gap(level: int = 4) -> None:
    """Emit a vertical spacer using the spacing scale (1–8)."""
    level = max(1, min(10, level))
    st.markdown(f"<div class='masef-gap-{level}'></div>", unsafe_allow_html=True)


def section_header(label: str, *, kicker: str | None = None, line: bool = True) -> None:
    """Render a section header with optional kicker and hairline.

    Replaces ``st.markdown("**...**")`` for section titles.
    """
    parts: list[str] = []
    if kicker:
        parts.append(f"<div class='masef-section-kicker'>{kicker}</div>")
    parts.append(f"<div class='masef-section-label'>{label}</div>")
    if line:
        parts.append("<div class='masef-section-line'></div>")
    st.markdown(
        f"<div class='masef-section-header'>{''.join(parts)}</div>",
        unsafe_allow_html=True,
    )


def render_empty(
    title: str,
    body: str = "",
    *,
    icon: str | None = None,
    action_label: str | None = None,
) -> bool:
    """Render a full-width empty-state card.

    Returns True if the user clicked the action button (if provided).
    """
    icon_html = ""
    if icon:
        icon_html = f"<div class='masef-empty-icon'>{icons.sized(icon, 32)}</div>"

    body_html = f"<div class='masef-empty-body'>{body}</div>" if body else ""

    st.markdown(
        f'<div class="masef-empty">{icon_html}<div class="masef-empty-title">{title}</div>{body_html}</div>',
        unsafe_allow_html=True,
    )

    if action_label:
        return st.button(action_label, use_container_width=True)
    return False
