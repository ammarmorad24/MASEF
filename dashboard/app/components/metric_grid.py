"""Metric grid — layout helper that arranges scorecards in columns.

Handles orphan items: if the last row has fewer items than ``cols``,
the items are still placed left-aligned but at consistent width.
"""

from __future__ import annotations

from typing import Sequence

import streamlit as st

from app.components.scorecard import render_scorecard


def render_grid(
    items: Sequence[tuple[str, str, str, str] | tuple[str, str, str, str, str]],
    cols: int = 4,
) -> None:
    """Render a grid of scorecards.

    Each item is ``(label, value, accent, subtitle)`` or
    ``(label, value, accent, subtitle, help_text)``.
    """
    if not items:
        return

    actual_cols = min(cols, len(items))
    rows = [items[i : i + actual_cols] for i in range(0, len(items), actual_cols)]

    for row in rows:
        columns = st.columns(actual_cols)
        for idx, item in enumerate(row):
            label = item[0]
            value = item[1]
            accent = item[2]
            subtitle = item[3]
            help_text = item[4] if len(item) > 4 else ""
            with columns[idx]:
                render_scorecard(
                    label, value, accent=accent, subtitle=subtitle, help_text=help_text
                )
