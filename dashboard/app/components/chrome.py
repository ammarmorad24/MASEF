"""Hero stage header component — the branded block at the top of every stage."""

from __future__ import annotations

import streamlit as st


def hero(kicker: str, title: str, subtitle: str | None = None) -> None:
    """Render the .masef-hero block with kicker, title, and optional subtitle."""
    sub_html = ""
    if subtitle:
        sub_html = f"<div class='masef-hero-sub'>{subtitle}</div>"
    st.markdown(
        f"""
        <div class="masef-hero">
          <div class="masef-hero-kicker">{kicker}</div>
          <h2 class="masef-hero-title">{title}</h2>
          {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
