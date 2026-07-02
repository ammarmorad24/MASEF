"""Cover page and one-page Executive Dashboard (Page 2).

The executive dashboard provides a traffic-light summary that managers
can read in 30 seconds: pipeline status, layer health, critical issues,
highest-priority action, and most reliable / problematic components.
"""

from __future__ import annotations

from datetime import datetime

from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, Spacer, Table, TableStyle

from app.reports.diagnostics._theme import (
    BG_RAISED,
    BG_SURFACE,
    CONTENT_W,
    GREEN,
    AMBER,
    RED,
    GRID_LINE,
    ORANGE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    fmt,
    render_grid,
)
from app.reports.diagnostics._thresholds import DiagnosticThresholds
from app.results.store import ResultStore


# ── Traffic-light colours for inline Paragraph text ────────────────────

_TL_HEX = {"healthy": "#4FBF8B", "moderate": "#D9A441", "critical": "#E5484D", "unknown": "#8A94A3"}
_TL_LABEL = {"healthy": "Healthy", "moderate": "Moderate", "critical": "Critical", "unknown": "N/A"}
_TL_DOT = {"healthy": "🟢", "moderate": "🟡", "critical": "🔴", "unknown": "⚪"}


def _tl_para(status: str, label: str, styles: dict) -> str:
    """Return a traffic-light line as raw HTML for a Paragraph."""
    dot = _TL_DOT.get(status, "⚪")
    colour = _TL_HEX.get(status, "#8A94A3")
    return f'{dot}  {label}  —  <font color="{colour}"><b>{_TL_LABEL.get(status, "N/A")}</b></font>'


# ── Cover page ─────────────────────────────────────────────────────────

def build_cover(story: list, store: ResultStore, styles: dict) -> None:
    """Add the branded cover page."""
    story.append(Spacer(1, 2 * inch))
    story.append(Paragraph("MASEF", styles["cover_title"]))
    story.append(Spacer(1, 6))
    story.append(Paragraph("Full Pipeline Diagnostics Report", styles["cover_sub"]))
    story.append(Spacer(1, 0.5 * inch))

    manifest = store.manifest()
    if manifest:
        example = manifest.get("example_name", "—")
        layers = ", ".join(manifest.get("layers", [])) or "—"
        updated = (manifest.get("updated_at") or "—")[:19]
        story.append(Paragraph(f"Evaluation: {example}", styles["body"]))
        story.append(Paragraph(f"Layers: {layers}", styles["body"]))
        story.append(Paragraph(f"Evaluated: {updated}", styles["body"]))

    story.append(Spacer(1, 0.3 * inch))
    story.append(
        Paragraph(
            f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            styles["body"],
        )
    )
    story.append(PageBreak())


# ── Executive Dashboard (Page 2) ───────────────────────────────────────

def build_executive_dashboard(
    story: list,
    store: ResultStore,
    styles: dict,
    layer_statuses: dict[str, str],
    findings: dict,
    thresholds: DiagnosticThresholds,
) -> None:
    """Build the one-page executive dashboard.

    Parameters
    ----------
    layer_statuses:
        Mapping of layer name → traffic-light status (healthy/moderate/critical).
    findings:
        Dict with keys: critical_count, warning_count, healthy_count,
        total_metrics, highest_priority, most_reliable, most_problematic,
        recommended_action, overall_status.
    """
    story.append(Paragraph("Executive Dashboard", styles["section"]))
    story.append(Spacer(1, 8))

    # ── Overall Pipeline Status ────────────────────────────────────────
    overall = findings.get("overall_status", "unknown")
    overall_colour = _TL_HEX.get(overall, "#8A94A3")
    overall_label = _TL_LABEL.get(overall, "N/A")
    overall_dot = _TL_DOT.get(overall, "⚪")

    story.append(
        Paragraph(
            f'<para alignment="center"><font size="14"><b>Overall Pipeline Status</b></font></para>',
            styles["body"],
        )
    )
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            f'<para alignment="center"><font color="{overall_colour}" size="18"><b>{overall_dot}  {overall_label.upper()}</b></font></para>',
            styles["body"],
        )
    )
    story.append(Spacer(1, 16))

    # ── Layer Traffic Lights ───────────────────────────────────────────
    story.append(Paragraph("Layer Status", styles["subsection"]))
    tl_lines = []
    for layer_name, status in layer_statuses.items():
        display = layer_name.replace("_", " ").title() + " Layer"
        tl_lines.append(
            _tl_para(status, display, styles)
        )
    if tl_lines:
        for line in tl_lines:
            story.append(Paragraph(line, styles["body"]))
        story.append(Spacer(1, 12))
    else:
        story.append(Paragraph("No layer data available.", styles["body"]))
        story.append(Spacer(1, 12))

    # ── Key Counts ─────────────────────────────────────────────────────
    story.append(Paragraph("Diagnostic Summary", styles["subsection"]))
    story.extend(render_grid([
        ("Critical Issues", str(findings.get("critical_count", 0))),
        ("Warnings", str(findings.get("warning_count", 0))),
        ("Healthy Layers", str(findings.get("healthy_count", 0))),
        ("Total Metrics Analysed", str(findings.get("total_metrics", 0))),
    ], styles))
    story.append(Spacer(1, 12))

    # ── Highlights ─────────────────────────────────────────────────────
    story.append(Paragraph("Key Findings", styles["subsection"]))
    highlights = [
        ("Highest Priority", findings.get("highest_priority", "—")),
        ("Most Reliable Layer", findings.get("most_reliable", "—")),
        ("Most Problematic Component", findings.get("most_problematic", "—")),
        ("Recommended Next Action", findings.get("recommended_action", "—")),
    ]
    story.extend(render_grid(highlights, styles))

    story.append(PageBreak())
