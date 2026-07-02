"""Orchestrates the assembly of all diagnostic sections into a single PDF document.
"""

from __future__ import annotations

import io
import logging

from reportlab.platypus import SimpleDocTemplate

from app.reports.diagnostics._theme import (
    PAGE_H,
    PAGE_W,
    make_styles,
    page_bg,
)
from app.reports.diagnostics._thresholds import load_thresholds
from app.reports.diagnostics.executive import build_cover, build_executive_dashboard
from app.reports.diagnostics.failure_chain import build_failure_chain
from app.reports.diagnostics.layers import build_layer_diagnostics
from app.reports.diagnostics.agents import build_agent_diagnostics
from app.reports.diagnostics.tools import build_tool_diagnostics
from app.reports.diagnostics.workflow import build_workflow_diagnostics
from app.reports.diagnostics.metrics import build_metrics
from app.reports.diagnostics.interpretation import build_interpretation
from app.reports.diagnostics.recommendations import build_recommendations
from app.reports.diagnostics.assessment import build_assessment
from app.reports.diagnostics.appendix import build_appendix

from app.results.store import ResultStore

log = logging.getLogger(__name__)


def build_diagnostics_pdf(store: ResultStore) -> bytes:
    """Build the comprehensive diagnostics PDF report and return bytes.

    Orchestrates the modular sections:
      1. Cover Page
      2. Executive Dashboard (Page 2)
      3. Failure Chain visual analysis
      4. Layer Diagnostics
      5. Agent Diagnostics
      6. Tool Diagnostics
      7. Workflow Diagnostics
      8. Global Metric Analysis
      9. Diagnostic Interpretation
      10. Prioritised Recommendations
      11. Final Pipeline Assessment
      12. Appendix
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=(PAGE_W, PAGE_H),
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54,
    )

    styles = make_styles()
    thresholds = load_thresholds()
    manifest = store.manifest()

    story: list = []

    # 1. Cover page
    build_cover(story, store, styles)

    # ── Run diagnostics to collect state before dashboard page ──────
    temp_story: list = []
    layer_statuses, all_issues = build_layer_diagnostics(temp_story, store, styles, thresholds, manifest)
    agent_findings = build_agent_diagnostics(temp_story, store, styles, thresholds)
    tool_findings = build_tool_diagnostics(temp_story, store, styles, thresholds)
    workflow_findings = build_workflow_diagnostics(temp_story, store, styles, thresholds)
    total_metrics = build_metrics(temp_story, store, styles, thresholds)
    interpretations = build_interpretation(temp_story, store, styles, thresholds, all_issues)
    recommendations = build_recommendations(temp_story, store, styles, thresholds)

    # Calculate executive dashboard metrics
    critical_count = len([i for i in all_issues if i.get("severity") == "critical"])
    warning_count = len([i for i in all_issues if i.get("severity") == "major"])
    healthy_count = len([v for v in layer_statuses.values() if v == "healthy"])

    # Determine overall pipeline status
    if "critical" in layer_statuses.values():
        overall_status = "critical"
    elif "moderate" in layer_statuses.values():
        overall_status = "moderate"
    else:
        overall_status = "healthy"

    highest_priority = "—"
    if recommendations:
        highest_priority = recommendations[0].get("recommendation", "—")

    most_reliable = "—"
    healthy_layers = [k for k, v in layer_statuses.items() if v == "healthy"]
    if healthy_layers:
        most_reliable = healthy_layers[0].replace("_", " ").title()

    most_problematic = "—"
    critical_layers = [k for k, v in layer_statuses.items() if v == "critical"]
    if critical_layers:
        most_problematic = critical_layers[0].replace("_", " ").title()
    elif all_issues:
        most_problematic = all_issues[0].get("component", all_issues[0].get("agent", all_issues[0].get("tool", "—")))

    recommended_action = "—"
    if recommendations:
        recommended_action = recommendations[0].get("recommendation", "—")

    findings = {
        "overall_status": overall_status,
        "critical_count": critical_count,
        "warning_count": warning_count,
        "healthy_count": healthy_count,
        "total_metrics": total_metrics,
        "highest_priority": highest_priority,
        "most_reliable": most_reliable,
        "most_problematic": most_problematic,
        "recommended_action": recommended_action,
    }

    # Rebuild story in correct sequence so page order is perfect:
    story = []
    build_cover(story, store, styles)
    build_executive_dashboard(story, store, styles, layer_statuses, findings, thresholds)
    build_failure_chain(story, store, styles, thresholds)
    build_layer_diagnostics(story, store, styles, thresholds, manifest)
    build_agent_diagnostics(story, store, styles, thresholds)
    build_tool_diagnostics(story, store, styles, thresholds)
    build_workflow_diagnostics(story, store, styles, thresholds)
    build_metrics(story, store, styles, thresholds)
    build_interpretation(story, store, styles, thresholds, all_issues)
    build_recommendations(story, store, styles, thresholds)
    build_assessment(story, styles, thresholds, layer_statuses, all_issues, recommendations, agent_findings)
    build_appendix(story, store, styles, thresholds, total_metrics)

    doc.build(story, onFirstPage=page_bg, onLaterPages=page_bg)
    return buffer.getvalue()
