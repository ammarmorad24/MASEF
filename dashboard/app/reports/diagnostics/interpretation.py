"""Diagnostic Interpretation section.

For each detected issue, provides:
- Root cause explanation (WHY)
- Metric interpretation (current value, expected range, status, explanation)
- Evidence traceability (agent, span, metric, source)
- Confidence score based on evidence availability
"""

from __future__ import annotations

from reportlab.platypus import Paragraph, Spacer, PageBreak

from app.reports.diagnostics._theme import (
    CHART_RED,
    CHART_AMBER,
    CHART_GREEN,
    fmt,
    short_name,
    render_grid,
    render_metric_card,
    render_impact_chain,
)
from app.reports.diagnostics._thresholds import DiagnosticThresholds
from app.results.store import ResultStore


_METRIC_INTERPRETATION = {
    "groundedness": {
        "expected": ">0.70",
        "explanation": "Evidence is partially grounded but contains unsupported claims.",
        "explanation_good": "Claims are well-supported by prior reasoning and tool outputs.",
    },
    "consistency": {
        "expected": ">0.60",
        "explanation": "Agent claims show partial alignment with context facts; some contradictions present.",
        "explanation_good": "Agent claims consistently align with context facts.",
    },
    "compliance": {
        "expected": ">0.70",
        "explanation": "Some agent outputs violate system prompt directives.",
        "explanation_good": "Agent outputs conform to system prompt directives.",
    },
    "feasibility": {
        "expected": ">0.60",
        "explanation": "Tool outputs partially contradict system constraints.",
        "explanation_good": "Tool outputs are consistent with system constraints.",
    },
    "graph_coherence": {
        "expected": ">0.50",
        "explanation": "Reasoning chain has disconnected or weakly-linked steps.",
        "explanation_good": "Reasoning chain forms a coherent logical structure.",
    },
    "global_reasoning": {
        "expected": ">0.50",
        "explanation": "Cross-agent reasoning aggregation has structural weaknesses.",
        "explanation_good": "Cross-agent reasoning forms a coherent global argument.",
    },
    "echo_chamber": {
        "expected": ">0.50",
        "explanation": "Agents produce highly similar outputs (low diversity).",
        "explanation_good": "Agents contribute diverse, non-redundant perspectives.",
    },
    "cognitive_depth": {
        "expected": ">0.50",
        "explanation": "Reasoning lacks sufficient depth and multi-step inference.",
        "explanation_good": "Reasoning demonstrates strong depth and complexity.",
    },
    "format_compliance": {
        "expected": ">80%",
        "explanation": "Output format violations detected; downstream parsing may be affected.",
        "explanation_good": "All outputs comply with format constraints.",
    },
    "knowledge_fidelity": {
        "expected": ">0.80",
        "explanation": "Agent output diverges significantly from tool-provided information.",
        "explanation_good": "Agent faithfully preserves tool-provided information.",
    },
}


def build_interpretation(
    story: list,
    store: ResultStore,
    styles: dict,
    thresholds: DiagnosticThresholds,
    all_issues: list[dict],
) -> list[dict]:
    """Build diagnostic interpretation with metric cards and evidence."""
    story.append(Paragraph("Diagnostic Interpretation", styles["section"]))
    story.append(Paragraph(
        "Each interpretation below maps a detected issue to its likely root cause, "
        "with metric interpretation showing current value vs expected range. "
        "Every diagnosis includes a confidence score based on evidence availability.",
        styles["body"],
    ))
    story.append(Spacer(1, 8))

    if not all_issues:
        story.append(Paragraph(
            "No significant issues detected across the evaluation.",
            styles["body"],
        ))
        story.append(PageBreak())
        return []

    interpretations: list[dict] = []
    seen_components = set()

    for issue in all_issues:
        comp = issue.get("component")
        if not comp or comp == "Unknown":
            comp = "Unidentified component"

        severity = issue.get("severity", "minor")
        evidence = issue.get("evidence", "—")
        confidence = issue.get("confidence", "medium")

        if severity not in ("critical", "major", "minor"):
            continue

        # Avoid duplicate components
        comp_key = f"{comp}:{issue.get('issue', '')}"
        if comp_key in seen_components:
            continue
        seen_components.add(comp_key)

        # Extract metric name for interpretation
        metric_key = _extract_metric_key(comp, issue.get("issue", ""))
        interp = _METRIC_INTERPRETATION.get(metric_key, {})

        # Determine metric value from the issue evidence
        metric_value = _extract_metric_value(evidence)
        expected = interp.get("expected", ">0.50")
        status = "critical" if severity == "critical" else ("moderate" if severity == "major" else "healthy")

        explanation = interp.get("explanation", "Metric is below acceptable threshold.")
        if status == "healthy":
            explanation = interp.get("explanation_good", explanation)

        interpretation = {
            "component": comp,
            "issue": issue.get("issue", "—"),
            "severity": severity,
            "confidence": confidence,
            "evidence": evidence,
            "metric_key": metric_key,
            "metric_value": metric_value,
            "expected": expected,
            "status": status,
        }
        interpretations.append(interpretation)

        # Render
        colour = {"critical": "#E5484D", "major": "#D9A441", "minor": "#8A94A3"}.get(severity, "#8A94A3")

        story.append(Paragraph(
            f'<font color="{colour}"><b>[{severity.upper()}]</b></font>  '
            f'<font color="#F2924A">{comp}</font>',
            styles["body_bold"],
        ))
        story.append(Spacer(1, 4))

        # Metric interpretation card
        label = metric_key.replace("_", " ").title() if metric_key else comp
        story.extend(render_metric_card(
            label,
            metric_value,
            expected,
            status,
            explanation,
            styles,
        ))

        # Evidence block
        evidence_items = [
            ("Issue", issue.get("issue", "—")),
            ("Evidence", evidence),
            ("Confidence", f'<font color="{_confidence_color(confidence)}">{confidence.upper()}</font>'),
        ]

        # Extract trace references
        agent_ref = _extract_field(evidence, "agent")
        if not agent_ref:
            agent_ref = issue.get("agent", "")
        if agent_ref:
            evidence_items.insert(0, ("Agent", short_name(agent_ref)))

        span_ref = _extract_field(evidence, "span")
        if span_ref:
            evidence_items.append(("Span ID", span_ref))

        source_ref = _extract_source(evidence)
        if source_ref:
            evidence_items.append(("Source File", source_ref))

        story.extend(render_grid(evidence_items, styles))
        story.append(Spacer(1, 8))

    # ── Interpretation Summary ────────────────────────────────────────
    story.append(Paragraph("Interpretation Summary", styles["subsection"]))

    critical_cnt = len([i for i in interpretations if i["severity"] == "critical"])
    major_cnt = len([i for i in interpretations if i["severity"] == "major"])
    minor_cnt = len([i for i in interpretations if i["severity"] == "minor"])
    high_conf = len([i for i in interpretations if i["confidence"] == "high"])

    story.extend(render_grid([
        ("Total Interpretations", str(len(interpretations))),
        ("Critical", str(critical_cnt)),
        ("Major", str(major_cnt)),
        ("Minor", str(minor_cnt)),
        ("High-Confidence Diagnoses", str(high_conf)),
    ], styles))

    story.append(Spacer(1, 12))
    story.append(PageBreak())
    return interpretations


def _extract_metric_key(component: str, issue: str) -> str:
    """Try to identify the metric key from component/issue text."""
    combined = f"{component} {issue}".lower()
    for key in _METRIC_INTERPRETATION:
        if key in combined:
            return key
    if "format" in combined and "compliance" in combined:
        return "format_compliance"
    if "fidelity" in combined:
        return "knowledge_fidelity"
    return ""


def _extract_metric_value(evidence: str) -> float | None:
    """Try to extract a numeric value from evidence text."""
    import re
    patterns = [
        r'=\s*([\d.]+)',
        r'rate\s*=?\s*([\d.]+)',
        r'scored\s+([\d.]+)',
        r'\(([\d.]+)\)',
    ]
    for pattern in patterns:
        m = re.search(pattern, evidence)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                continue
    return None


def _extract_field(text: str, field: str) -> str:
    """Extract a named field from evidence text."""
    if f"{field}=" in text:
        parts = text.split(f"{field}=")
        if len(parts) > 1:
            return parts[1].split()[0].rstrip(",.:;")
    return ""


def _extract_source(evidence: str) -> str:
    """Extract source file reference from evidence text."""
    if ".json" in evidence:
        parts = evidence.split()
        for part in parts:
            if ".json" in part:
                return part.rstrip(",.:;→")
    return ""


def _confidence_color(level: str) -> str:
    return {"high": "#4FBF8B", "medium": "#D9A441", "low": "#E5484D"}.get(level, "#8A94A3")
