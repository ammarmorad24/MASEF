"""Diagnostic Interpretation section.

Infers likely contributing components based on available evaluation
outputs. Never claims causality unless explicitly supported by trace
data. Every interpretation is tagged with a confidence level and
grounding evidence.
"""

from __future__ import annotations

from reportlab.platypus import Paragraph, Spacer, PageBreak

from app.reports.diagnostics._theme import (
    fmt,
    short_name,
    render_grid,
)
from app.reports.diagnostics._thresholds import DiagnosticThresholds
from app.results.store import ResultStore


def build_interpretation(
    story: list,
    store: ResultStore,
    styles: dict,
    thresholds: DiagnosticThresholds,
    all_issues: list[dict],
) -> list[dict]:
    """Build diagnostic interpretation from collected issues.

    Parameters
    ----------
    all_issues:
        Combined list of issues from all diagnostic sections.

    Returns
    -------
    interpretations:
        List of interpretation dicts with component, confidence, evidence.
    """
    story.append(Paragraph("Diagnostic Interpretation", styles["section"]))
    story.append(Paragraph(
        "Interpretations below infer likely contributing components based on "
        "available evaluation outputs. They do not claim causality unless "
        "explicitly supported by trace data.",
        styles["body"],
    ))
    story.append(Spacer(1, 8))

    if not all_issues:
        story.append(Paragraph(
            "No significant issues detected across the evaluation. "
            "Evidence insufficient to suggest any component degradation.",
            styles["body"],
        ))
        story.append(PageBreak())
        return []

    interpretations: list[dict] = []

    for issue in all_issues:
        # Determine component
        comp = issue.get("component")
        if not comp or comp == "Unknown":
            # Map "Unknown" to scientific warning
            comp = "Evidence insufficient to isolate contributing component"
            
        severity = issue.get("severity", "minor")
        evidence = issue.get("evidence", "—")
        confidence = issue.get("confidence", "medium")

        # Skip if it is not an actual issue
        if severity not in ("critical", "major", "minor"):
            continue

        # Trace references parsing (extract Step IDs if present)
        trace_step_ref = "—"
        if "Step" in evidence:
            parts = evidence.split("step")
            if len(parts) > 1:
                trace_step_ref = f"Trace Step {parts[1].split()[0].strip(',.')}"
            else:
                parts = evidence.split("Step")
                if len(parts) > 1:
                    trace_step_ref = f"Trace Step {parts[1].split()[0].strip(',.')}"

        interpretation = {
            "component": comp,
            "issue": issue.get("issue", "—"),
            "severity": severity,
            "confidence": confidence,
            "evidence": evidence,
            "trace_step": trace_step_ref,
        }
        interpretations.append(interpretation)

        # Render
        colour = {"critical": "#E5484D", "major": "#D9A441", "minor": "#8A94A3"}.get(severity, "#8A94A3")
        
        items = [
            ("Likely Contributing Component", comp),
            ("Issue Detected", issue.get("issue", "—")),
            ("Severity", f'<font color="{colour}">{severity.upper()}</font>'),
            ("Confidence Level", confidence.upper()),
            ("Grounding Evidence", evidence),
        ]
        if trace_step_ref != "—":
            items.append(("Affected Trace Reference", trace_step_ref))

        story.extend(render_grid(items, styles))
        story.append(Spacer(1, 6))

    story.append(Spacer(1, 8))
    story.append(Paragraph("Interpretation Summary", styles["subsection"]))
    
    critical_cnt = len([i for i in interpretations if i["severity"] == "critical"])
    major_cnt = len([i for i in interpretations if i["severity"] == "major"])
    minor_cnt = len([i for i in interpretations if i["severity"] == "minor"])
    
    story.extend(render_grid([
        ("Total Active Interpretations", str(len(interpretations))),
        ("Critical Failures", str(critical_cnt)),
        ("Major Issues", str(major_cnt)),
        ("Minor Observations", str(minor_cnt)),
    ], styles))

    story.append(Spacer(1, 12))
    story.append(PageBreak())
    return interpretations
