"""Scorecard — single instrument-style metric card."""

from __future__ import annotations

import streamlit as st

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
    """Render a single scorecard inside the current Streamlit column.

    Parameters
    ----------
    label : display label (IBM Plex Sans, muted).
    value : the big number or text (IBM Plex Mono, accented).
    accent : colour key — blue | orange | green | red | amber.
    subtitle : optional small text under the value.
    help_text : tooltip explanation shown on hover.
    """
    color = _ACCENT_VARS.get(accent, _ACCENT_VARS["blue"])
    sub_html = (
        f"<div style='font-size:11px;color:var(--text-faint);margin-top:2px;'>{subtitle}</div>"
        if subtitle
        else ""
    )
    
    help_html = ""
    if help_text:
        help_html = (
            f"&nbsp;<span style='cursor:help;color:var(--text-faint);font-size:11px;'"
            f" title=\"{help_text}\">ⓘ</span>"
        )

    st.markdown(
        f"""
        <div class="masef-card" style="border-left:2px solid {color};">
          <div style="font-size:12px;color:var(--text-muted);letter-spacing:0.06em;
                      text-transform:uppercase;font-family:'IBM Plex Mono',monospace;
                      display:flex;align-items:center;">
            {label}{help_html}
          </div>
          <div style="font-family:'IBM Plex Mono',monospace;font-size:22px;
                      font-weight:600;color:{color};margin-top:4px;">
            {value}
          </div>
          {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

