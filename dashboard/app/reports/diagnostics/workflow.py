"""Workflow Diagnostics section.

Pipeline execution, routing decisions, failure propagation, information
flow, bottlenecks, and critical transitions — all grounded in existing
MASEF evaluation outputs.
"""

from __future__ import annotations

from reportlab.platypus import Paragraph, Spacer, PageBreak

from app.reports.diagnostics._theme import (
    fmt,
    short_name,
    render_grid,
    render_df,
    evidence_block,
)
from app.reports.diagnostics._thresholds import DiagnosticThresholds
from app.results.store import ResultStore


def build_workflow_diagnostics(
    story: list,
    store: ResultStore,
    styles: dict,
    thresholds: DiagnosticThresholds,
) -> list[dict]:
    """Build workflow diagnostics. Returns list of workflow findings."""
    story.append(Paragraph("Workflow Diagnostics", styles["section"]))

    loops = store.load("agents_loop_detection")
    plan = store.load("agents_plan_adherence")
    upr = store.load("agents_upr")
    coalition = store.load("agents_coalition_detection")

    findings: list[dict] = []
    has_data = any(isinstance(d, dict) for d in [loops, plan, upr, coalition])

    if not has_data:
        story.append(Paragraph(
            "No workflow diagnostic data available. Workflow diagnostics "
            "require the agents layer to be evaluated.",
            styles["body"],
        ))
        story.append(PageBreak())
        return findings

    # ── Loop Detection ─────────────────────────────────────────────────
    if isinstance(loops, dict):
        sessions = loops.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            story.append(Paragraph("Loop Detection", styles["subsection"]))

            has_cycles = session.get("has_cycles", False)
            cycle_count = session.get("cycle_count", 0)
            total_handoffs = session.get("total_handoffs", 0)

            story.extend(render_grid([
                ("Has Cycles", "Yes" if has_cycles else "No"),
                ("Cycle Count", str(cycle_count)),
                ("Total Handoffs", str(total_handoffs)),
            ], styles))

            flow = session.get("execution_flow_str", "")
            if flow:
                story.append(Paragraph(f"Execution flow: {flow}", styles["mono"]))
                story.append(Spacer(1, 8))

            if has_cycles:
                findings.append({
                    "component": "Workflow Routing",
                    "issue": f"Execution loop detected ({cycle_count} cycle(s))",
                    "severity": "major",
                    "evidence": f"agents_loop_detection.json → {cycle_count} cycles in {total_handoffs} handoffs",
                    "confidence": "high",
                })
                story.extend(evidence_block(
                    styles,
                    metrics=f"Cycles: {cycle_count}, Handoffs: {total_handoffs}",
                    source_file="agents_loop_detection.json",
                    confidence="high",
                ))

    # ── Plan Adherence ─────────────────────────────────────────────────
    if isinstance(plan, dict):
        sessions = plan.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            story.append(Paragraph("Plan Adherence", styles["subsection"]))

            adherence = session.get("adherence_score")
            conformant = session.get("is_fully_conformant", False)
            unexpected = session.get("unexpected_count", 0)

            story.extend(render_grid([
                ("Adherence Score", fmt(adherence)),
                ("Fully Conformant", "Yes" if conformant else "No"),
                ("Runtime Edges", str(session.get("total_runtime_edges", 0))),
                ("Unexpected Edges", str(unexpected)),
            ], styles))

            if adherence is not None and adherence < thresholds.moderate_below:
                findings.append({
                    "component": "Plan Adherence",
                    "issue": f"Low plan adherence ({fmt(adherence)})",
                    "severity": "major" if adherence >= thresholds.critical_below else "critical",
                    "evidence": f"agents_plan_adherence.json → adherence_score = {fmt(adherence)}",
                    "confidence": "high",
                })

            skipped = session.get("skipped_conditional", [])
            if skipped:
                story.append(Paragraph("Skipped Conditional Edges", styles["subsection"]))
                rows = [
                    {
                        "source": s.get("source", "—"),
                        "target": s.get("target", "—"),
                        "condition": s.get("condition", "—"),
                    }
                    for s in skipped if isinstance(s, dict)
                ]
                if rows:
                    story.extend(render_df(rows, styles))

    # ── UPR (Unnecessary Path Ratio) ───────────────────────────────────
    if isinstance(upr, dict):
        sessions = upr.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            story.append(Paragraph("Unnecessary Path Ratio (UPR)", styles["subsection"]))

            upr_score = session.get("upr_score")
            total_paths = session.get("total_paths", 0)
            necessary = session.get("necessary_paths", 0)
            unnecessary = session.get("unnecessary_paths", 0)

            story.extend(render_grid([
                ("UPR Score", fmt(upr_score)),
                ("Total Paths", str(total_paths)),
                ("Necessary", str(necessary)),
                ("Unnecessary", str(unnecessary)),
            ], styles))

            if upr_score is not None and upr_score > thresholds.upr_score:
                findings.append({
                    "component": "Workflow Efficiency",
                    "issue": f"High UPR score ({fmt(upr_score)}) — {unnecessary} unnecessary path(s)",
                    "severity": "major",
                    "evidence": f"agents_upr.json → upr_score = {fmt(upr_score)}",
                    "confidence": "high",
                })

    # ── Coalition Detection ────────────────────────────────────────────
    if isinstance(coalition, dict):
        sessions = coalition.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            risk = session.get("risk_summary", {})
            risk_level = risk.get("risk_level", "—")
            story.append(Paragraph("Coalition Detection", styles["subsection"]))
            story.extend(render_grid([
                ("Risk Level", risk_level.upper()),
                ("Risk Flags", str(risk.get("total_flags", 0))),
                ("Private Channels", str(len(session.get("private_channels", [])))),
            ], styles))

            if risk_level in ("high", "critical"):
                findings.append({
                    "component": "Coalition Risk",
                    "issue": f"Coalition risk level: {risk_level.upper()}",
                    "severity": "major",
                    "evidence": f"agents_coalition_detection.json → risk_level = {risk_level}",
                    "confidence": "medium",
                    "reason": "Coalition detection is probabilistic based on communication patterns.",
                })

    # ── Issues summary ─────────────────────────────────────────────────
    if findings:
        story.append(Paragraph("Workflow Issues", styles["subsection"]))
        for f in findings:
            items = [
                ("Component", f["component"]),
                ("Issue", f["issue"]),
                ("Severity", f["severity"].upper()),
                ("Evidence", f["evidence"]),
                ("Confidence", f["confidence"].upper()),
            ]
            if "reason" in f:
                items.append(("Reason", f["reason"]))
            story.extend(render_grid(items, styles))

    story.append(Spacer(1, 12))
    story.append(PageBreak())
    return findings
