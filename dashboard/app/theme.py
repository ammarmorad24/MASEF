"""Palette constants and CSS/theme injection."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

BG_BASE = "#0A0E13"
BG_SURFACE = "#12171F"
BG_SURFACE_RAISED = "#1A2129"
BORDER_HAIRLINE = "#232C37"
TEXT_PRIMARY = "#EDEFF2"
TEXT_MUTED = "#8A94A3"
TEXT_FAINT = "#545E6B"
ACCENT_BLUE = "#5B8DEF"
ACCENT_ORANGE = "#F2924A"
ACCENT_RED = "#E5484D"
ACCENT_AMBER = "#D9A441"
ACCENT_GREEN = "#4FBF8B"

_STYLES_PATH = Path(__file__).resolve().parent / "styles.css"


def inject_theme() -> None:
    css = _STYLES_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

    if not st.session_state.get("_sweep_done"):
        st.session_state["_sweep_done"] = True
    else:
        st.markdown(
            "<style>.masef-topbar::after{display:none;}</style>",
            unsafe_allow_html=True,
        )
