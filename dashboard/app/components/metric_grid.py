"""Metric grid — layout helper that arranges scorecards in columns."""

from __future__ import annotations

from typing import Sequence

import streamlit as st

from app.components.scorecard import render_scorecard


def render_grid(
    items: Sequence[tuple[str, str, str, str] | tuple[str, str, str, str, str]],
    cols: int = 4,
) -> None:
    """Render a grid of scorecards.

    Each item is (label, value, accent, subtitle) or (label, value, accent, subtitle, help_text).
    """
    if not items:
        return
    columns = st.columns(min(cols, len(items)))
    for index, item in enumerate(items):
        label = item[0]
        value = item[1]
        accent = item[2]
        subtitle = item[3]
        help_text = item[4] if len(item) > 4 else ""
        with columns[index % len(columns)]:
            render_scorecard(label, value, accent=accent, subtitle=subtitle, help_text=help_text)

