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
from app.reports.diagnostics.root_cause import build_root_cause_analysis
from app.reports.diagnostics.key_metrics import build_key_metrics
from app.reports.diagnostics.component_health import build_component_health
from app.reports.diagnostics.execution_view import build_execution_view
from app.reports.diagnostics.recommendations import build_recommendations

# First-pass data collectors (output goes to temp_story, only return values used)
from app.reports.diagnostics.layers import build_layer_diagnostics
from app.reports.diagnostics.agents import build_agent_diagnostics
from app.reports.diagnostics.tools import build_tool_diagnostics
from app.reports.diagnostics.metrics import build_metrics

from app.results.store import ResultStore

log = logging.getLogger(__name__)


def build_diagnostics_pdf(store: ResultStore) -> bytes:
    """Build the diagnostics PDF report and return bytes.

    7-section structure (~10-15 pages):
      1.  Cover Page
      2.  Executive Dashboard
      3.  Root Cause Analysis
      4.  Key Metrics & Score Breakdown
      5.  Layer & Component Health
      6.  Execution & Communication
      7.  Prioritised Recommendations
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

    # ── First pass: collect diagnostic state ─────────────────────────────
    temp: list = []
    layer_statuses, all_issues = build_layer_diagnostics(temp, store, styles, thresholds, manifest)
    agent_findings = build_agent_diagnostics(temp, store, styles, thresholds)
    tool_findings = build_tool_diagnostics(temp, store, styles, thresholds)
    total_metrics = build_metrics(temp, store, styles, thresholds)
    recommendations = build_recommendations(temp, store, styles, thresholds)

    temp2: list = []
    diagnoses, correlations = build_root_cause_analysis(temp2, store, styles, thresholds)

    critical_count = len([i for i in all_issues if i.get("severity") == "critical"])
    warning_count = len([i for i in all_issues if i.get("severity") == "major"])
    healthy_count = len([v for v in layer_statuses.values() if v == "healthy"])

    if "critical" in layer_statuses.values():
        overall_status = "critical"
    elif "moderate" in layer_statuses.values():
        overall_status = "moderate"
    else:
        overall_status = "healthy"

    findings = {
        "overall_status": overall_status,
        "critical_count": critical_count,
        "warning_count": warning_count,
        "healthy_count": healthy_count,
        "total_metrics": total_metrics,
    }

    # ── Second pass: render in order ─────────────────────────────────────
    story: list = []

    # 1. Cover
    build_cover(story, store, styles)

    # 2. Executive Dashboard
    build_executive_dashboard(
        story, store, styles, layer_statuses, findings, thresholds,
        all_issues=all_issues,
        agent_findings=agent_findings,
        recommendations=recommendations,
        diagnoses=diagnoses,
    )

    # 3. Root Cause Analysis
    build_root_cause_analysis(story, store, styles, thresholds)

    # 4. Key Metrics & Score Breakdown
    build_key_metrics(story, store, styles, thresholds)

    # 5. Layer & Component Health
    build_component_health(
        story, store, styles, thresholds,
        layer_statuses, agent_findings, tool_findings,
    )

    # 6. Execution & Communication
    build_execution_view(story, store, styles, thresholds)

    # 7. Prioritised Recommendations
    build_recommendations(story, store, styles, thresholds)

    doc.build(story, onFirstPage=page_bg, onLaterPages=page_bg)
    return buffer.getvalue()
