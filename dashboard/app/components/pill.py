"""Status pill component — unified status indicator.

Replaces .masef-runchip, inline .masef-status-* spans, and ad-hoc "(locked)" text
with a single pill primitive that uses the .masef-pill CSS classes.
"""

from __future__ import annotations

import streamlit as st


def render_pill(
    label: str,
    variant: str = "neutral",
    *,
    large: bool = False,
    dot: bool = False,
) -> None:
    """Render an inline status pill.

    Parameters
    ----------
    label : text inside the pill.
    variant : ok | warn | err | info | neutral.
    large : use the larger pill size.
    dot : prepend a coloured dot before the label.
    """
    size_cls = " masef-pill--lg" if large else ""
    cls = f"masef-pill masef-pill--{variant}{size_cls}"
    dot_html = "<span class='masef-dot' style='width:6px;height:6px;'></span> " if dot else ""
    st.markdown(
        f"<span class='{cls}'>{dot_html}{label}</span>",
        unsafe_allow_html=True,
    )


def pill_html(
    label: str,
    variant: str = "neutral",
    *,
    large: bool = False,
) -> str:
    """Return raw HTML for a pill (for embedding in other markup)."""
    size_cls = " masef-pill--lg" if large else ""
    cls = f"masef-pill masef-pill--{variant}{size_cls}"
    return f"<span class='{cls}'>{label}</span>"
