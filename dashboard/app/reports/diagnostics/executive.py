"""Cover page and one-page Executive Dashboard (Page 2).

The executive dashboard provides a Pipeline Health score, top strengths
and weaknesses, and highest ROI fixes — all in a format that managers
can read in 60 seconds.
"""

from __future__ import annotations

from datetime import datetime

from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, Spacer

from app.reports.diagnostics._theme import (
    CHART_GREEN,
    CHART_AMBER,
    CHART_RED,
    fmt,
    render_grid,
    render_gauge_row,
)
from app.reports.diagnostics._thresholds import DiagnosticThresholds
from app.results.store import ResultStore


_TL_HEX = {"healthy": CHART_GREEN, "moderate": CHART_AMBER, "critical": CHART_RED, "unknown": "#5A6472"}
_TL_LABEL = {"healthy": "Healthy", "moderate": "Moderate", "critical": "Critical", "unknown": "N/A"}


def _tl_para(status: str, label: str) -> str:
    colour = _TL_HEX.get(status, "#5A6472")
    marker = {"healthy": "●", "moderate": "●", "critical": "●"}.get(status, "○")
    return f'<font color="{colour}">{marker}</font>  {label}  —  <font color="{colour}"><b>{_TL_LABEL.get(status, "N/A")}</b></font>'


def _compute_pipeline_health(
    layer_statuses: dict[str, str],
    findings: dict,
    agent_findings: list[dict],
) -> int:
    if not layer_statuses:
        return 0
    score = 100
    layer_weights = {"healthy": 0, "moderate": -10, "critical": -25, "unknown": -5}
    for status in layer_statuses.values():
        score += layer_weights.get(status, -5)
    score -= findings.get("critical_count", 0) * 8
    score -= findings.get("warning_count", 0) * 3
    if agent_findings:
        low_agents = sum(1 for a in agent_findings if (a.get("score") or 0) < 0.5)
        score -= low_agents * 5
    return max(0, min(100, score))


def _identify_strengths_weaknesses(
    layer_statuses: dict[str, str],
    all_issues: list[dict],
    agent_findings: list[dict],
    store: ResultStore,
) -> tuple[list[str], list[str]]:
    strengths = []
    weaknesses = []

    for layer, status in layer_statuses.items():
        display = layer.replace("_", " ").title()
        if status == "healthy":
            strengths.append(f"{display} layer operating within expected parameters")
        elif status == "critical":
            weaknesses.append(f"{display} layer has critical issues")

    if agent_findings:
        best = max(agent_findings, key=lambda a: a.get("score") or 0)
        worst = min(agent_findings, key=lambda a: a.get("score") or 0)
        if (best.get("score") or 0) >= 0.7:
            strengths.append(f"{best['agent']} shows strong reasoning ({fmt(best.get('score'), 3)})")
        if (worst.get("score") or 0) < 0.5:
            weaknesses.append(f"{worst['agent']} has weak reasoning ({fmt(worst.get('score'), 3)})")

    mas_report = store.load("artifact_mas_scoring")
    if isinstance(mas_report, dict):
        all_metrics = {}
        all_metrics.update(mas_report.get("headline", {}))
        all_metrics.update(mas_report.get("metrics", {}))
        all_metrics.update(mas_report.get("aggregates", {}))
        for key, entry in all_metrics.items():
            if not isinstance(entry, dict):
                continue
            flag = entry.get("flag", "")
            label = key.replace("mas_", "").replace("_", " ").title()
            score = entry.get("score")
            if flag == "excellent" and score is not None:
                strengths.append(f"{label}: {fmt(score, 3)} (excellent)")
            elif flag == "critical" and score is not None:
                weaknesses.append(f"{label}: {fmt(score, 3)} (critical)")

    compliance = store.load("format_compliance")
    if isinstance(compliance, dict):
        rate = compliance.get("overall_compliance_rate", 0)
        if rate and rate >= 0.9:
            strengths.append(f"Format compliance: {rate*100:.0f}%")

    return strengths[:3], weaknesses[:3]


def _estimate_roi_fixes(
    recommendations: list[dict],
    diagnoses: list[dict],
) -> list[tuple[str, str]]:
    roi_fixes = []
    for rec in recommendations[:3]:
        priority = rec.get("priority", "minor")
        component = rec.get("affected_component", "—")
        rec_text = rec.get("recommendation", "—")
        if priority == "critical":
            gain = "10-20% pipeline score improvement"
        elif priority == "major":
            gain = "5-10% pipeline score improvement"
        else:
            gain = "2-5% pipeline score improvement"
        roi_fixes.append((
            f"[{priority.upper()}] {component}",
            f"{rec_text[:100]}... → Est. {gain}",
        ))
    return roi_fixes


# ── Cover page ─────────────────────────────────────────────────────────

def build_cover(story: list, store: ResultStore, styles: dict) -> None:
    story.append(Spacer(1, 2 * inch))
    story.append(Paragraph("MASEF", styles["cover_title"]))
    story.append(Spacer(1, 6))
    story.append(Paragraph("Full Pipeline Diagnostics Report", styles["cover_sub"]))
    story.append(Spacer(1, 0.5 * inch))

    manifest = store.manifest()
    if manifest:
        example = manifest.get("example_name", "—")
        manifest_layers = list(manifest.get("layers", []))
        known_prefixes = {"artifact", "performance", "agents", "tools"}
        for prefix in known_prefixes:
            traces_file = f"{prefix}_layer_traces"
            if prefix not in manifest_layers and store.load(traces_file) is not None:
                manifest_layers.append(prefix)
        if "artifact" not in manifest_layers and store.load("roscoe") is not None:
            manifest_layers.append("artifact")
        layers = ", ".join(sorted(set(manifest_layers))) or "—"
        updated = (manifest.get("updated_at") or "—")[:19]
        story.append(Paragraph(f"Evaluation: {example}", styles["body"]))
        story.append(Paragraph(f"Layers: {layers}", styles["body"]))
        story.append(Paragraph(f"Evaluated: {updated}", styles["body"]))

    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph(
        f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        styles["body"],
    ))
    story.append(PageBreak())


# ── Executive Dashboard (Page 2) ───────────────────────────────────────

def build_executive_dashboard(
    story: list,
    store: ResultStore,
    styles: dict,
    layer_statuses: dict[str, str],
    findings: dict,
    thresholds: DiagnosticThresholds,
    *,
    all_issues: list | None = None,
    agent_findings: list | None = None,
    recommendations: list | None = None,
    diagnoses: list | None = None,
) -> None:
    all_issues = all_issues or []
    agent_findings = agent_findings or []
    recommendations = recommendations or []
    diagnoses = diagnoses or []

    story.append(Paragraph("Executive Dashboard", styles["section"]))
    story.append(Spacer(1, 8))

    # ── Pipeline Health Score ────────────────────────────────────────────
    health = _compute_pipeline_health(layer_statuses, findings, agent_findings)
    if health >= 70:
        health_color = CHART_GREEN
        health_label = "HEALTHY"
    elif health >= 50:
        health_color = CHART_AMBER
        health_label = "MODERATE"
    else:
        health_color = CHART_RED
        health_label = "CRITICAL"

    story.append(Paragraph("Pipeline Health", styles["exec_label"]))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        f'<font color="{health_color}"><b>{health}/100</b></font>',
        styles["exec_title"],
    ))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        f'<font color="{health_color}">{health_label}</font>',
        styles["exec_status"],
    ))
    story.append(Spacer(1, 16))

    # ── Gauge row ────────────────────────────────────────────────────────
    mas_report = store.load("artifact_mas_scoring")
    gauge_data = [(health / 100, "Pipeline Health", 1.0)]
    if isinstance(mas_report, dict):
        headline = mas_report.get("headline", {})
        combined = headline.get("mas_combined_score", {})
        if isinstance(combined, dict) and combined.get("score") is not None:
            gauge_data.append((combined["score"], "MAS Score", 1.0))
        rqs = headline.get("reasoning_quality_score", {})
        if isinstance(rqs, dict) and rqs.get("score") is not None:
            gauge_data.append((rqs["score"], "Reasoning Quality", 1.0))

    if len(gauge_data) >= 2:
        story.extend(render_gauge_row(gauge_data[:3], styles))
        story.append(Spacer(1, 8))

    # ── Layer Traffic Lights ─────────────────────────────────────────────
    story.append(Paragraph("Layer Status", styles["subsection"]))
    for layer_name, status in layer_statuses.items():
        display = layer_name.replace("_", " ").title() + " Layer"
        story.append(Paragraph(_tl_para(status, display), styles["body"]))
    if not layer_statuses:
        story.append(Paragraph("No layer data available.", styles["body"]))
    story.append(Spacer(1, 12))

    # ── Top 3 Strengths / Top 3 Weaknesses ───────────────────────────────
    strengths, weaknesses = _identify_strengths_weaknesses(
        layer_statuses, all_issues, agent_findings, store,
    )

    if strengths:
        story.append(Paragraph("Top Strengths", styles["subsection"]))
        for s in strengths:
            story.append(Paragraph(
                f'<font color="{CHART_GREEN}">✓</font> {s}', styles["body"],
            ))
        story.append(Spacer(1, 8))

    if weaknesses:
        story.append(Paragraph("Top Weaknesses", styles["subsection"]))
        for w in weaknesses:
            story.append(Paragraph(
                f'<font color="{CHART_RED}">✗</font> {w}', styles["body"],
            ))
        story.append(Spacer(1, 8))

    # ── Highest ROI Fixes ────────────────────────────────────────────────
    roi_fixes = _estimate_roi_fixes(recommendations, diagnoses)
    if roi_fixes:
        story.append(Paragraph("Highest ROI Fixes", styles["subsection"]))
        for fix_label, fix_desc in roi_fixes:
            story.extend(render_grid([(fix_label, fix_desc)], styles))

    story.append(PageBreak())
