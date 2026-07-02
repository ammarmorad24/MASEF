"""Final Pipeline Assessment section.

Summarises the overall health of the MASEF evaluation.  Highlights the
strongest components, weakest components, major risks, and highest-impact
engineering improvements.
"""

from __future__ import annotations

from reportlab.platypus import Paragraph, Spacer, PageBreak

from app.reports.diagnostics._theme import (
    fmt,
    render_grid,
)
from app.reports.diagnostics._thresholds import DiagnosticThresholds


def build_assessment(
    story: list,
    styles: dict,
    thresholds: DiagnosticThresholds,
    layer_statuses: dict[str, str],
    all_issues: list[dict],
    recommendations: list[dict],
    agent_findings: list[dict],
) -> None:
    """Build the final pipeline assessment section."""
    story.append(Paragraph("Final Pipeline Assessment", styles["section"]))

    # ── Overall Status ─────────────────────────────────────────────────
    if layer_statuses:
        healthy = [k for k, v in layer_statuses.items() if v == "healthy"]
        moderate = [k for k, v in layer_statuses.items() if v == "moderate"]
        critical = [k for k, v in layer_statuses.items() if v == "critical"]

        if critical:
            overall = "critical"
            summary = "The pipeline has critical issues requiring immediate attention."
        elif moderate:
            overall = "moderate"
            summary = "The pipeline is functional but has areas needing improvement."
        elif healthy:
            overall = "healthy"
            summary = "The pipeline is operating within expected parameters."
        else:
            overall = "unknown"
            summary = "Insufficient data to assess pipeline health."

        colour = {"healthy": "#4FBF8B", "moderate": "#D9A441", "critical": "#E5484D", "unknown": "#8A94A3"}.get(overall, "#8A94A3")
        story.append(Paragraph(
            f'Overall Pipeline Status: <font color="{colour}"><b>{overall.upper()}</b></font>',
            styles["body_bold"],
        ))
        story.append(Paragraph(summary, styles["body"]))
        story.append(Spacer(1, 12))

        # Strongest / weakest
        if healthy:
            story.append(Paragraph("Strongest Components", styles["subsection"]))
            story.extend(render_grid([
                ("Healthy Layers", ", ".join(l.replace("_", " ").title() for l in healthy)),
            ], styles))

        if critical:
            story.append(Paragraph("Weakest Components", styles["subsection"]))
            story.extend(render_grid([
                ("Critical Layers", ", ".join(l.replace("_", " ").title() for l in critical)),
            ], styles))

        if moderate:
            story.append(Paragraph("Components Needing Attention", styles["subsection"]))
            story.extend(render_grid([
                ("Moderate Layers", ", ".join(l.replace("_", " ").title() for l in moderate)),
            ], styles))

    # ── Agent highlights ───────────────────────────────────────────────
    if agent_findings:
        best = max(agent_findings, key=lambda a: a.get("score") or 0)
        worst = min(agent_findings, key=lambda a: a.get("score") or 0)
        story.append(Paragraph("Agent Highlights", styles["subsection"]))
        story.extend(render_grid([
            ("Best Performing Agent", f"{best['agent']} ({fmt(best.get('score'), 4)})"),
            ("Needs Most Improvement", f"{worst['agent']} ({fmt(worst.get('score'), 4)})"),
        ], styles))

    # ── Risk summary ───────────────────────────────────────────────────
    critical_issues = [i for i in all_issues if i.get("severity") == "critical"]
    if critical_issues:
        story.append(Paragraph("Major Risks", styles["subsection"]))
        for issue in critical_issues[:5]:
            story.append(Paragraph(
                f'• {issue.get("issue", "—")}',
                styles["body"],
            ))
        story.append(Spacer(1, 8))

    # ── Top recommendations ────────────────────────────────────────────
    if recommendations:
        story.append(Paragraph("Highest-Impact Improvements", styles["subsection"]))
        for rec in recommendations[:3]:
            priority = rec.get("priority", "minor").upper()
            colour = {"CRITICAL": "#E5484D", "MAJOR": "#D9A441", "MINOR": "#8A94A3"}.get(priority, "#8A94A3")
            story.append(Paragraph(
                f'<font color="{colour}">[{priority}]</font> {rec.get("recommendation", "—")}',
                styles["body"],
            ))
        story.append(Spacer(1, 8))

    if not layer_statuses and not agent_findings:
        story.append(Paragraph(
            "Insufficient evaluation data to produce a comprehensive assessment. "
            "Run a full MASEF evaluation with multiple layers to get detailed diagnostics.",
            styles["body"],
        ))

    story.append(Spacer(1, 12))
    story.append(PageBreak())
