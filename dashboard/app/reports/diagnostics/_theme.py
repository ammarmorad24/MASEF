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

# ── MASEF colour palette — light mode (hex → reportlab) ──────────────────

BG_BASE = rl_colors.HexColor("#FFFFFF")
BG_SURFACE = rl_colors.HexColor("#F5F7FA")
BG_RAISED = rl_colors.HexColor("#EAEEF3")
ORANGE = rl_colors.HexColor("#D97B2B")
BLUE = rl_colors.HexColor("#3B6FD4")
GREEN = rl_colors.HexColor("#1D8A56")
RED = rl_colors.HexColor("#D13438")
AMBER = rl_colors.HexColor("#B8860B")
TEXT_PRIMARY = rl_colors.HexColor("#1A2129")
TEXT_MUTED = rl_colors.HexColor("#5A6472")
GRID_LINE = rl_colors.HexColor("#D0D6DF")

# Hex strings for Plotly charts (stronger on white)
CHART_ORANGE = "#D97B2B"
CHART_BLUE = "#3B6FD4"
CHART_GREEN = "#1D8A56"
CHART_RED = "#D13438"
CHART_AMBER = "#B8860B"

PAGE_W, PAGE_H = letter
CONTENT_W = PAGE_W - 2 * inch  # 6.5 inch usable width

# Hex strings mirroring the rl_colors — single source of truth for Plotly
_BG_HEX = "#FFFFFF"
_SURFACE_HEX = "#F5F7FA"
_RAISED_HEX = "#EAEEF3"
_TEXT_HEX = "#1A2129"
_MUTED_HEX = "#5A6472"
_GRID_HEX = "#D0D6DF"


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
        paper_bgcolor=_BG_HEX,
        plot_bgcolor=_SURFACE_HEX,
        font=dict(family="Arial", color=_TEXT_HEX, size=12),
        xaxis=dict(gridcolor=_GRID_HEX, zerolinecolor=_GRID_HEX),
        yaxis=dict(gridcolor=_GRID_HEX, zerolinecolor=_GRID_HEX),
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


CHART_PURPLE = "#7C3AED"
CHART_CYAN = "#0891B2"
CHART_PINK = "#DB2777"

SEVERITY_HEX = {"critical": CHART_RED, "major": CHART_AMBER, "minor": "#5A6472", "healthy": CHART_GREEN}
SEVERITY_ORDER = {"critical": 0, "major": 1, "minor": 2}


def render_gauge(
    value: float,
    label: str,
    *,
    max_val: float = 1.0,
    target_width_pt: float = CONTENT_W * 0.48,
) -> Image | None:
    """Render a semi-circular gauge for a single metric."""
    norm = min(max(value / max_val, 0), 1.0)
    if norm >= 0.7:
        bar_color = CHART_GREEN
    elif norm >= 0.5:
        bar_color = CHART_AMBER
    else:
        bar_color = CHART_RED

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number=dict(font=dict(size=28, color=_TEXT_HEX), valueformat=".2f" if max_val <= 1.0 else ",.0f"),
        title=dict(text=label, font=dict(size=14, color=_MUTED_HEX)),
        gauge=dict(
            axis=dict(range=[0, max_val], tickcolor=_MUTED_HEX, tickfont=dict(color=_MUTED_HEX)),
            bar=dict(color=bar_color),
            bgcolor=_RAISED_HEX,
            borderwidth=0,
            steps=[
                dict(range=[0, max_val * 0.3], color="rgba(209,52,56,0.10)"),
                dict(range=[max_val * 0.3, max_val * 0.7], color="rgba(184,134,11,0.10)"),
                dict(range=[max_val * 0.7, max_val], color="rgba(29,138,86,0.10)"),
            ],
            threshold=dict(line=dict(color=_MUTED_HEX, width=2), thickness=0.75, value=max_val * 0.7),
        ),
    ))
    fig.update_layout(height=200, margin=dict(l=30, r=30, t=50, b=10))
    return render_fig(fig, target_width_pt=target_width_pt)


def render_gauge_row(gauges: list[tuple[float, str, float]], styles: dict) -> list:
    """Render 2-3 gauges side-by-side as a table row."""
    images = []
    for value, label, max_val in gauges:
        img = render_gauge(value, label, max_val=max_val, target_width_pt=CONTENT_W / len(gauges) - 8)
        if img:
            images.append(img)
    if not images:
        return []
    data = [images]
    col_w = CONTENT_W / len(images)
    t = Table(data, colWidths=[col_w] * len(images))
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BG_SURFACE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return [t, Spacer(1, 8)]


def render_waterfall(
    labels: list[str],
    values: list[float],
    *,
    title: str = "",
    target_width_pt: float = CONTENT_W,
) -> Image | None:
    """Render a waterfall chart showing cumulative contribution."""
    measures = ["relative"] * len(values)
    if labels and values:
        measures[-1] = "total"
    fig = go.Figure(go.Waterfall(
        orientation="v",
        x=labels,
        y=values,
        measure=measures,
        connector=dict(line=dict(color=_GRID_HEX, width=1)),
        increasing=dict(marker=dict(color=CHART_GREEN)),
        decreasing=dict(marker=dict(color=CHART_RED)),
        totals=dict(marker=dict(color=CHART_ORANGE)),
        text=[f"{v:+.3f}" if abs(v) < 10 else f"{v:+,.0f}" for v in values],
        textposition="outside",
        textfont=dict(color=_TEXT_HEX, size=10),
    ))
    if title:
        fig.update_layout(title=dict(text=title, font=dict(color=_TEXT_HEX, size=13)))
    fig.update_layout(height=300)
    return render_fig(fig, target_width_pt=target_width_pt)


def render_heatmap(
    z: list[list[float]],
    x_labels: list[str],
    y_labels: list[str],
    *,
    title: str = "",
    colorscale: str = "RdYlGn",
    target_width_pt: float = CONTENT_W,
) -> Image | None:
    """Render a heatmap."""
    fig = go.Figure(go.Heatmap(
        z=z, x=x_labels, y=y_labels,
        colorscale=colorscale,
        texttemplate="%{z:.2f}",
        textfont=dict(size=10, color=_TEXT_HEX),
        hoverinfo="z",
        colorbar=dict(tickfont=dict(color=_MUTED_HEX)),
    ))
    if title:
        fig.update_layout(title=dict(text=title, font=dict(color=_TEXT_HEX, size=13)))
    fig.update_layout(height=max(200, 40 * len(y_labels) + 80))
    return render_fig(fig, target_width_pt=target_width_pt)


def render_timeline_chart(
    events: list[dict],
    *,
    title: str = "Execution Timeline",
    target_width_pt: float = CONTENT_W,
) -> Image | None:
    """Render a horizontal Gantt-style timeline.

    Each event: {label, start_ms, end_ms, color (optional)}
    """
    if not events:
        return None
    labels = [e["label"] for e in events]
    starts = [e["start_ms"] for e in events]
    durations = [e["end_ms"] - e["start_ms"] for e in events]
    colors = [e.get("color", CHART_ORANGE) for e in events]

    fig = go.Figure()
    for i, (label, start, dur, color) in enumerate(zip(labels, starts, durations, colors)):
        fig.add_trace(go.Bar(
            y=[label], x=[dur], base=[start],
            orientation="h", marker_color=color,
            text=[f"{dur:,.0f}ms"], textposition="inside",
            textfont=dict(color="#FFFFFF", size=9),
            showlegend=False,
            hovertext=f"{label}: {start:,.0f}ms → {start+dur:,.0f}ms ({dur:,.0f}ms)",
        ))
    fig.update_layout(
        barmode="overlay", height=max(200, 32 * len(events) + 60),
        xaxis_title="Time (ms)",
        yaxis=dict(autorange="reversed"),
    )
    if title:
        fig.update_layout(title=dict(text=title, font=dict(color=_TEXT_HEX, size=13)))
    return render_fig(fig, target_width_pt=target_width_pt)


def render_sankey(
    sources: list[int],
    targets: list[int],
    values: list[float],
    labels: list[str],
    *,
    title: str = "",
    target_width_pt: float = CONTENT_W,
) -> Image | None:
    """Render a Sankey flow diagram."""
    palette = [CHART_ORANGE, CHART_BLUE, CHART_GREEN, CHART_AMBER, CHART_RED, CHART_PURPLE, CHART_CYAN]
    node_colors = [palette[i % len(palette)] for i in range(len(labels))]
    link_colors = [f"rgba(217,123,43,0.25)" for _ in sources]
    fig = go.Figure(go.Sankey(
        node=dict(pad=15, thickness=20, label=labels, color=node_colors,
                  line=dict(color=_GRID_HEX, width=0.5)),
        link=dict(source=sources, target=targets, value=values, color=link_colors),
    ))
    if title:
        fig.update_layout(title=dict(text=title, font=dict(color=_TEXT_HEX, size=13)))
    fig.update_layout(height=350)
    return render_fig(fig, target_width_pt=target_width_pt)


def render_radar(
    categories: list[str],
    values: list[float],
    *,
    title: str = "",
    target_width_pt: float = CONTENT_W,
) -> Image | None:
    """Render a radar/polar chart."""
    fig = go.Figure(go.Scatterpolar(
        r=values + [values[0]],
        theta=categories + [categories[0]],
        fill="toself",
        marker_color=CHART_ORANGE,
        line_color=CHART_ORANGE,
        fillcolor="rgba(217,123,43,0.15)",
    ))
    fig.update_layout(
        polar=dict(
            bgcolor=_SURFACE_HEX,
            radialaxis=dict(visible=True, range=[0, max(1.0, max(values) * 1.1)], gridcolor=_GRID_HEX),
            angularaxis=dict(gridcolor=_GRID_HEX),
        ),
        height=350, showlegend=False,
    )
    if title:
        fig.update_layout(title=dict(text=title, font=dict(color=_TEXT_HEX, size=13)))
    return render_fig(fig, target_width_pt=target_width_pt)


def render_impact_chain(chain: list[tuple[str, str, str]], styles: dict) -> list:
    """Render a vertical impact propagation chain.

    Each tuple: (component, status_text, colour_hex)
    Renders as:  [Component] status → arrow → [Component] status → ...
    """
    if not chain:
        return []
    table_data = []
    for i, (comp, status_text, colour) in enumerate(chain):
        if i > 0:
            arrow_p = Paragraph(f'<font size="14" color="{CHART_ORANGE}">↓</font>', styles.get("exec_label", styles["body"]))
            table_data.append([arrow_p, ""])
        comp_p = Paragraph(f"<b>{comp}</b>", styles["cell_header"])
        status_p = Paragraph(f'<font color="{colour}">{status_text}</font>', styles["body_bold"])
        table_data.append([comp_p, status_p])

    t = Table(table_data, colWidths=[CONTENT_W * 0.4, CONTENT_W * 0.6])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BG_SURFACE),
        ("GRID", (0, 0), (-1, -1), 0.5, GRID_LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    return [t, Spacer(1, 8)]


def render_metric_card(
    name: str,
    value: float | None,
    expected_range: str,
    status: str,
    explanation: str,
    styles: dict,
) -> list:
    """Render a metric interpretation card with value/expected/status/explanation."""
    colour = {"healthy": CHART_GREEN, "moderate": CHART_AMBER, "critical": CHART_RED}.get(status, "#5A6472")
    items = [
        (name, fmt(value, 4) if isinstance(value, float) and value <= 10 else fmt(value)),
        ("Expected Range", expected_range),
        ("Status", f'<font color="{colour}"><b>{status.upper()}</b></font>'),
        ("Interpretation", explanation),
    ]
    return render_grid(items, styles)


def page_bg(canvas, doc) -> None:
    """White background + footer for every page."""
    canvas.saveState()
    canvas.setFillColor(BG_BASE)
    canvas.rect(0, 0, PAGE_W, PAGE_H, fill=1, stroke=0)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(TEXT_MUTED)
    canvas.drawString(inch, 0.5 * inch, "MASEF Diagnostics Report")
    canvas.drawRightString(PAGE_W - inch, 0.5 * inch, f"Page {doc.page}")
    canvas.restoreState()
