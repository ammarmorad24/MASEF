"""Final Pipeline Assessment section.

Summarises the overall health of the MASEF evaluation. Highlights the
strongest components, weakest components, major risks, highest-impact
improvements, and cross-layer correlation summary.
"""

from __future__ import annotations

from reportlab.platypus import Paragraph, Spacer, PageBreak

from app.reports.diagnostics._theme import (
    CHART_GREEN,
    CHART_AMBER,
    CHART_RED,
    fmt,
    short_name,
    render_grid,
    render_impact_chain,
    render_heatmap,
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
    *,
    diagnoses: list[dict] | None = None,
    correlations: list[dict] | None = None,
) -> None:
    """Build the final pipeline assessment section."""
    diagnoses = diagnoses or []
    correlations = correlations or []

    story.append(Paragraph("Final Pipeline Assessment", styles["section"]))

    # ── Overall Status ────────────────────────────────────────────────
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

    # ── Agent highlights ──────────────────────────────────────────────
    if agent_findings:
        scored = [a for a in agent_findings if a.get("score") is not None]
        if scored:
            best = max(scored, key=lambda a: a["score"])
            worst = min(scored, key=lambda a: a["score"])
            story.append(Paragraph("Agent Highlights", styles["subsection"]))

            items = [
                ("Best Performing Agent", f"{best['agent']} ({fmt(best.get('score'), 4)})"),
                ("Needs Most Improvement", f"{worst['agent']} ({fmt(worst.get('score'), 4)})"),
            ]

            if len(scored) > 1:
                deviation = max(a["score"] for a in scored) - min(a["score"] for a in scored)
                items.append(("Largest Score Deviation", fmt(deviation, 4)))
                avg_score = sum(a["score"] for a in scored) / len(scored)
                items.append(("Average Agent Score", fmt(avg_score, 4)))

            story.extend(render_grid(items, styles))

    # ── Root Cause Summary ────────────────────────────────────────────
    if diagnoses:
        story.append(Paragraph("Root Cause Summary", styles["subsection"]))
        categories = {}
        for d in diagnoses:
            cat = d.get("category", "Unknown")
            categories[cat] = categories.get(cat, 0) + 1

        cat_items = [(cat, str(count)) for cat, count in sorted(categories.items(), key=lambda x: -x[1])]
        cat_items.insert(0, ("Total Root Causes", str(len(diagnoses))))
        story.extend(render_grid(cat_items, styles))

    # ── Cross-Layer Correlation Summary ───────────────────────────────
    if correlations:
        story.append(Paragraph("Cross-Layer Dependencies", styles["subsection"]))
        for corr in correlations:
            story.append(Paragraph(
                f'<font color="#F2924A"><b>{corr["chain"]}</b></font>  '
                f'[{corr["confidence"].upper()}]',
                styles["body_bold"],
            ))
            story.append(Paragraph(corr["description"][:200], styles["body"]))
            story.append(Spacer(1, 4))

    # ── Agent-Metric Heatmap ──────────────────────────────────────────
    if agent_findings and len(agent_findings) >= 2:
        agents_with_detail = [a for a in agent_findings if a.get("strengths") or a.get("weaknesses")]
        if len(agents_with_detail) >= 2:
            agent_labels = [a["agent"] for a in agents_with_detail]
            # Create a simple score heatmap
            scores = [a.get("score") or 0 for a in agents_with_detail]
            z = [[s] for s in scores]
            img = render_heatmap(
                z, ["Reasoning Score"], agent_labels,
                title="Agent Performance Heatmap",
            )
            if img:
                story.append(Paragraph("Agent Performance Overview", styles["subsection"]))
                story.append(img)
                story.append(Spacer(1, 8))

    # ── Risk summary ─────────────────────────────────────────────────
    critical_issues = [i for i in all_issues if i.get("severity") == "critical"]
    if critical_issues:
        story.append(Paragraph("Major Risks", styles["subsection"]))
        for issue in critical_issues[:5]:
            story.append(Paragraph(
                f'<font color="#E5484D">✗</font> {issue.get("issue", "—")}',
                styles["body"],
            ))
        story.append(Spacer(1, 8))

    # ── Top recommendations ───────────────────────────────────────────
    if recommendations:
        story.append(Paragraph("Highest-Impact Improvements", styles["subsection"]))
        for rec in recommendations[:3]:
            priority = rec.get("priority", "minor").upper()
            colour = {"CRITICAL": "#E5484D", "MAJOR": "#D9A441", "MINOR": "#8A94A3"}.get(priority, "#8A94A3")
            story.append(Paragraph(
                f'<font color="{colour}">[{priority}]</font> {rec.get("recommendation", "—")[:150]}',
                styles["body"],
            ))
            actions = rec.get("engineering_actions", [])
            if actions:
                for action in actions[:2]:
                    story.append(Paragraph(f"  → {action}", styles["body"]))
        story.append(Spacer(1, 8))

    # ── Improvement Potential ─────────────────────────────────────────
    if recommendations or diagnoses:
        story.append(Paragraph("Improvement Potential", styles["subsection"]))
        critical_recs = sum(1 for r in recommendations if r.get("priority") == "critical")
        major_recs = sum(1 for r in recommendations if r.get("priority") == "major")
        root_causes = len(diagnoses)
        est_gain = min(40, critical_recs * 12 + major_recs * 5)

        story.extend(render_grid([
            ("Critical Recommendations", str(critical_recs)),
            ("Major Recommendations", str(major_recs)),
            ("Root Causes Identified", str(root_causes)),
            ("Estimated Gain (if all critical fixed)", f"+{est_gain}% pipeline health" if est_gain > 0 else "—"),
        ], styles))

    if not layer_statuses and not agent_findings:
        story.append(Paragraph(
            "Insufficient evaluation data to produce a comprehensive assessment. "
            "Run a full MASEF evaluation with multiple layers to get detailed diagnostics.",
            styles["body"],
        ))

    story.append(Spacer(1, 12))
    story.append(PageBreak())
