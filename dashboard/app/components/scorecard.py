"""Scorecard — single instrument-style metric card.

Uses the .masef-scorecard CSS classes from styles.css, with the accent
colour passed via the --card-accent custom property.
"""

from __future__ import annotations

import streamlit as st

from app.components import icons

_ACCENT_VARS = {
    "blue": "var(--accent-blue)",
    "orange": "var(--accent-orange)",
    "green": "var(--accent-green)",
    "red": "var(--accent-red)",
    "amber": "var(--accent-amber)",
}


def render_scorecard(
    label: str,
    value: str,
    *,
    accent: str = "blue",
    subtitle: str = "",
    help_text: str = "",
) -> None:
    color = _ACCENT_VARS.get(accent, _ACCENT_VARS["blue"])

    sub_html = (
        f"<div class='masef-scorecard-sub'>{subtitle}</div>" if subtitle else ""
    )

    help_html = ""
    if help_text:
        help_html = (
            f"<span class='masef-scorecard-help' title=\"{help_text}\">"
            f"{icons.colored(icons.INFO, 'var(--text-faint)')}</span>"
        )

    st.markdown(
        f'<div class="masef-scorecard" style="--card-accent:{color};"><div class="masef-scorecard-label">{label}{help_html}</div><div class="masef-scorecard-value">{value}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )
