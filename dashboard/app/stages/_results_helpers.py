"""Shared rendering helpers for the Results stage and Results Explorer.

Extracted so both the immediate post-run view and the Analyze workflow
share the same formatting, theming, and empty-state treatment.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from app.components import icons
from app.components.primitives import section_gap


def fmt(value, decimals: int = 2) -> str:
    """Safe numeric formatter — handles None, float, int, str."""
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.{decimals}f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def empty(title: str, body: str = "") -> None:
    """Render a card-style empty state (no data available for this section)."""
    icon_html = icons.colored(icons.EMPTY, "var(--text-faint)")
    body_html = f"<div class='masef-empty-body'>{body}</div>" if body else ""
    st.markdown(
        f'<div class="masef-empty"><div class="masef-empty-icon">{icons.sized(icon_html, 28)}</div><div class="masef-empty-title">{title}</div>{body_html}</div>',
        unsafe_allow_html=True,
    )


def plotly_theme(fig: go.Figure) -> go.Figure:
    """Apply the MASEF dark theme to a Plotly figure."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(18,23,31,0.6)",
        font=dict(family="IBM Plex Sans", color="#EDEFF2", size=12),
        margin=dict(l=20, r=20, t=30, b=20),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.06,
            xanchor="left",
            x=0,
            font=dict(size=11),
        ),
        xaxis=dict(gridcolor="#232C37", zerolinecolor="#232C37"),
        yaxis=dict(gridcolor="#232C37", zerolinecolor="#232C37"),
    )
    return fig


# Standard chart colours keyed by semantic role
CHART_ORANGE = "#F2924A"
CHART_BLUE = "#5B8DEF"
CHART_GREEN = "#4FBF8B"
CHART_RED = "#E5484D"
CHART_AMBER = "#D9A441"
