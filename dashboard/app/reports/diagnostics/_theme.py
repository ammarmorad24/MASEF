"""Shared colours, styles, and reportlab helpers for the diagnostics report.

Reuses the MASEF brand palette from the dashboard and provides common
rendering utilities (figures, tables, grids) that every section module
imports.
"""

from __future__ import annotations

import io
import logging
from typing import Any

import plotly.graph_objects as go
import plotly.io as pio

from reportlab.lib import colors as rl_colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

log = logging.getLogger(__name__)

# ── MASEF colour palette (hex → reportlab) ─────────────────────────────

BG_BASE = rl_colors.HexColor("#0A0E13")
BG_SURFACE = rl_colors.HexColor("#12171F")
BG_RAISED = rl_colors.HexColor("#1A2129")
ORANGE = rl_colors.HexColor("#F2924A")
BLUE = rl_colors.HexColor("#5B8DEF")
GREEN = rl_colors.HexColor("#4FBF8B")
RED = rl_colors.HexColor("#E5484D")
AMBER = rl_colors.HexColor("#D9A441")
TEXT_PRIMARY = rl_colors.HexColor("#E4E7EB")
TEXT_MUTED = rl_colors.HexColor("#8A94A3")
GRID_LINE = rl_colors.HexColor("#232C37")

# Hex strings for Plotly charts
CHART_ORANGE = "#F2924A"
CHART_BLUE = "#5B8DEF"
CHART_GREEN = "#4FBF8B"
CHART_RED = "#E5484D"
CHART_AMBER = "#D9A441"

PAGE_W, PAGE_H = letter
CONTENT_W = PAGE_W - 2 * inch  # 6.5 inch usable width


# ── Paragraph styles ───────────────────────────────────────────────────

def make_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "cover_title": ParagraphStyle(
            "cover_title", parent=base["Normal"],
            fontName="Helvetica-Bold", fontSize=28, leading=34,
            textColor=TEXT_PRIMARY, alignment=TA_CENTER,
        ),
        "cover_sub": ParagraphStyle(
            "cover_sub", parent=base["Normal"],
            fontName="Helvetica", fontSize=13, leading=18,
            textColor=TEXT_MUTED, alignment=TA_CENTER,
        ),
        "section": ParagraphStyle(
            "section", parent=base["Normal"],
            fontName="Helvetica-Bold", fontSize=16, leading=22,
            textColor=ORANGE, spaceBefore=18, spaceAfter=8,
        ),
        "subsection": ParagraphStyle(
            "subsection", parent=base["Normal"],
            fontName="Helvetica-Bold", fontSize=12, leading=16,
            textColor=TEXT_PRIMARY, spaceBefore=12, spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "body", parent=base["Normal"],
            fontName="Helvetica", fontSize=10, leading=14,
            textColor=TEXT_MUTED,
        ),
        "body_bold": ParagraphStyle(
            "body_bold", parent=base["Normal"],
            fontName="Helvetica-Bold", fontSize=10, leading=14,
            textColor=TEXT_PRIMARY,
        ),
        "mono": ParagraphStyle(
            "mono", parent=base["Normal"],
            fontName="Courier", fontSize=9, leading=12,
            textColor=TEXT_PRIMARY,
        ),
        "cell": ParagraphStyle(
            "cell", parent=base["Normal"],
            fontName="Helvetica", fontSize=9, leading=12,
            textColor=TEXT_PRIMARY,
        ),
        "cell_header": ParagraphStyle(
            "cell_header", parent=base["Normal"],
            fontName="Helvetica-Bold", fontSize=9, leading=12,
            textColor=ORANGE,
        ),
        # Executive dashboard specific
        "exec_title": ParagraphStyle(
            "exec_title", parent=base["Normal"],
            fontName="Helvetica-Bold", fontSize=22, leading=28,
            textColor=TEXT_PRIMARY, alignment=TA_CENTER,
        ),
        "exec_status": ParagraphStyle(
            "exec_status", parent=base["Normal"],
            fontName="Helvetica-Bold", fontSize=18, leading=24,
            textColor=ORANGE, alignment=TA_CENTER,
        ),
        "exec_label": ParagraphStyle(
            "exec_label", parent=base["Normal"],
            fontName="Helvetica", fontSize=10, leading=14,
            textColor=TEXT_MUTED, alignment=TA_CENTER,
        ),
        "exec_value": ParagraphStyle(
            "exec_value", parent=base["Normal"],
            fontName="Helvetica-Bold", fontSize=14, leading=18,
            textColor=TEXT_PRIMARY, alignment=TA_CENTER,
        ),
    }


# ── Formatting helpers ─────────────────────────────────────────────────

def fmt(value: Any, decimals: int = 2) -> str:
    """Safe numeric formatter — handles None, float, int, str."""
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.{decimals}f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def short_name(agent: str) -> str:
    """Produce a clean short display name from an agent key."""
    return (
        agent
        .replace("_agent", "")
        .replace("Agent_", "")
        .replace("_", " ")
        .title()
    )


# ── Traffic light ──────────────────────────────────────────────────────

STATUS_COLORS = {
    "healthy": GREEN,
    "moderate": AMBER,
    "critical": RED,
    "unknown": TEXT_MUTED,
}

STATUS_EMOJI = {
    "healthy": "●",    # green
    "moderate": "●",   # amber
    "critical": "●",   # red
    "unknown": "○",
}


def status_para(status: str, styles: dict) -> Paragraph:
    """Return a coloured status Paragraph."""
    color = STATUS_COLORS.get(status, TEXT_MUTED)
    label = status.upper()
    return Paragraph(
        f'<font color="{color.hexval()}">{STATUS_EMOJI.get(status, "○")}  {label}</font>',
        styles["body_bold"],
    )


# ── Confidence label ───────────────────────────────────────────────────

CONFIDENCE_COLORS = {
    "high": GREEN,
    "medium": AMBER,
    "low": RED,
}


def confidence_label(level: str) -> str:
    """Return formatted confidence string for embedding in cells."""
    return level.upper()


# ── Rendering helpers ──────────────────────────────────────────────────

def render_fig(fig: go.Figure, target_width_pt: float = CONTENT_W) -> Image | None:
    """Convert a Plotly figure to a reportlab Image."""
    fig.update_layout(
        paper_bgcolor="#0A0E13",
        plot_bgcolor="#12171F",
        font=dict(family="Arial", color="#E4E7EB", size=12),
        xaxis=dict(gridcolor="#232C37", zerolinecolor="#232C37"),
        yaxis=dict(gridcolor="#232C37", zerolinecolor="#232C37"),
    )
    h = fig.layout.height or 400
    w = 1000
    try:
        png = pio.to_image(fig, format="png", scale=2, width=w, height=h)
    except Exception as exc:
        log.warning("Failed to render Plotly figure: %s", exc)
        return None
    ratio = h / w
    img_h = target_width_pt * ratio
    return Image(io.BytesIO(png), width=target_width_pt, height=img_h)


def render_grid(items: list[tuple], styles: dict) -> list:
    """Convert metric-grid items to reportlab flowables.

    Each item is (label, value).
    """
    if not items:
        return []
    data = []
    for label, value, *_rest in items:
        data.append([
            Paragraph(str(label), styles["cell_header"]),
            Paragraph(str(value), styles["cell"]),
        ])
    t = Table(data, colWidths=[CONTENT_W * 0.45, CONTENT_W * 0.55])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BG_SURFACE),
        ("TEXTCOLOR", (0, 0), (-1, -1), TEXT_PRIMARY),
        ("GRID", (0, 0), (-1, -1), 0.5, GRID_LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    return [t, Spacer(1, 8)]


def render_df(rows: list[dict], styles: dict, max_rows: int = 100) -> list:
    """Convert a list of dicts to a reportlab Table."""
    if not rows:
        return []
    truncated = rows[:max_rows]
    headers = list(truncated[0].keys())
    n_cols = len(headers)
    col_w = CONTENT_W / n_cols

    data = [[Paragraph(str(h), styles["cell_header"]) for h in headers]]
    for row in truncated:
        data.append([Paragraph(str(row.get(h, "")), styles["cell"]) for h in headers])

    t = Table(data, colWidths=[col_w] * n_cols)
    style_cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), BG_RAISED),
        ("BACKGROUND", (0, 1), (-1, -1), BG_SURFACE),
        ("TEXTCOLOR", (0, 0), (-1, -1), TEXT_PRIMARY),
        ("GRID", (0, 0), (-1, -1), 0.5, GRID_LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    t.setStyle(TableStyle(style_cmds))

    flowables = [t]
    if len(rows) > max_rows:
        flowables.append(Paragraph(f"... {len(rows) - max_rows} more rows truncated", styles["body"]))
    flowables.append(Spacer(1, 8))
    return flowables


def evidence_block(
    styles: dict,
    *,
    metrics: str = "",
    source_file: str = "",
    agent: str = "",
    tool: str = "",
    confidence: str = "",
    reason: str = "",
) -> list:
    """Render a standardised evidence block appended to any diagnosis."""
    items = []
    if metrics:
        items.append(("Relevant Metrics", metrics))
    if source_file:
        items.append(("Source File", source_file))
    if agent:
        items.append(("Relevant Agent", agent))
    if tool:
        items.append(("Relevant Tool", tool))
    if confidence:
        items.append(("Confidence", confidence_label(confidence)))
    if reason:
        items.append(("Reason", reason))
    if not items:
        return []
    return render_grid(items, styles)


def page_bg(canvas, doc) -> None:
    """Dark background + footer for every page."""
    canvas.saveState()
    canvas.setFillColor(BG_BASE)
    canvas.rect(0, 0, PAGE_W, PAGE_H, fill=1, stroke=0)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(TEXT_MUTED)
    canvas.drawString(inch, 0.5 * inch, "MASEF Diagnostics Report")
    canvas.drawRightString(PAGE_W - inch, 0.5 * inch, f"Page {doc.page}")
    canvas.restoreState()
