"""Tool Diagnostics section.

Reports on tool reliability, failure rates, execution quality, and
downstream impact on reasoning — all grounded in existing trace data.
"""

from __future__ import annotations

from reportlab.platypus import Paragraph, Spacer, PageBreak

import plotly.graph_objects as go

from app.reports.diagnostics._theme import (
    fmt,
    short_name,
    render_grid,
    render_df,
    render_fig,
    evidence_block,
    CHART_ORANGE,
    CHART_BLUE,
    CHART_GREEN,
    CHART_RED,
)
from app.reports.diagnostics._thresholds import DiagnosticThresholds
from app.results.store import ResultStore


def build_tool_diagnostics(
    story: list,
    store: ResultStore,
    styles: dict,
    thresholds: DiagnosticThresholds,
) -> list[dict]:
    """Build tool diagnostics. Returns list of tool-level findings."""
    story.append(Paragraph("Tool Diagnostics", styles["section"]))

    traces = store.load("tools_layer_traces")
    findings: list[dict] = []

    if not isinstance(traces, dict):
        story.append(Paragraph(
            "No tools layer data available. Tool diagnostics require the "
            "tools layer to be evaluated.",
            styles["body"],
        ))
        story.append(PageBreak())
        return findings

    # ── Overview ───────────────────────────────────────────────────────
    total_tools = traces.get("total_tools", 0)
    invoked = traces.get("total_invoked_tools", 0)
    total_inv = traces.get("total_invocations", 0)

    story.extend(render_grid([
        ("Total Tools Defined", str(total_tools)),
        ("Tools Actually Invoked", str(invoked)),
        ("Total Invocations", str(total_inv)),
        ("Sessions", str(traces.get("total_sessions", 0))),
    ], styles))

    # ── Tool profiles ──────────────────────────────────────────────────
    profiles = traces.get("tool_profiles", {})
    if profiles:
        story.append(Paragraph("Tool Profiles", styles["subsection"]))
        rows = []
        for tname, tdata in profiles.items():
            if not isinstance(tdata, dict):
                continue
            bound = tdata.get("bound_to_agents", [])
            rows.append({
                "tool": tname,
                "invoked": "Yes" if tdata.get("invoked") else "No",
                "calls": str(tdata.get("invocation_count", 0)),
                "bound_to": ", ".join(short_name(a) for a in bound) if bound else "—",
            })
        if rows:
            story.extend(render_df(rows, styles))

    # ── Per-tool reliability ───────────────────────────────────────────
    sessions = traces.get("sessions", [])
    all_invocations: list[dict] = []
    for sess in sessions:
        if isinstance(sess, dict):
            for inv in sess.get("invocations", []):
                if isinstance(inv, dict):
                    all_invocations.append(inv)

    if all_invocations:
        # Compute per-tool stats
        tool_stats: dict[str, dict] = {}
        for inv in all_invocations:
            tname = inv.get("tool_name", "unknown")
            status = inv.get("status", "unknown")
            dur = inv.get("duration_ms", 0)
            entry = tool_stats.setdefault(tname, {
                "total": 0, "success": 0, "fail": 0,
                "durations": [], "agents": set(),
            })
            entry["total"] += 1
            entry["durations"].append(dur)
            entry["agents"].add(inv.get("calling_agent", "unknown"))
            if status in ("success", "ok", "completed"):
                entry["success"] += 1
            elif status in ("error", "fail", "failed", "timeout"):
                entry["fail"] += 1

        story.append(Paragraph("Tool Reliability", styles["subsection"]))
        reliability_rows = []
        for tname, stats in tool_stats.items():
            total = stats["total"]
            fail_rate = stats["fail"] / total if total > 0 else 0.0
            avg_dur = sum(stats["durations"]) / len(stats["durations"]) if stats["durations"] else 0
            reliability_rows.append({
                "tool": tname,
                "calls": str(total),
                "failures": str(stats["fail"]),
                "failure_rate": f"{fail_rate:.1%}",
                "avg_ms": f"{avg_dur:.1f}",
            })
            # Issue detection
            if fail_rate > thresholds.tool_failure_rate:
                finding = {
                    "tool": tname,
                    "issue": f"High failure rate ({fail_rate:.1%})",
                    "severity": "critical" if fail_rate > 0.5 else "major",
                    "evidence": f"tools_layer_traces.json → {stats['fail']}/{total} failures",
                    "confidence": "high",
                }
                findings.append(finding)

        if reliability_rows:
            story.extend(render_df(reliability_rows, styles))

        # Per-tool latency chart
        tools_sorted = list(tool_stats.keys())
        avg_lat = [
            sum(tool_stats[t]["durations"]) / len(tool_stats[t]["durations"])
            if tool_stats[t]["durations"] else 0
            for t in tools_sorted
        ]
        if avg_lat:
            story.append(Paragraph("Per-Tool Average Latency", styles["subsection"]))
            fig = go.Figure(go.Bar(
                x=tools_sorted, y=avg_lat,
                marker_color=CHART_ORANGE,
                text=[f"{v:.1f} ms" for v in avg_lat],
                textposition="auto",
                textfont=dict(color="#EDEFF2", size=11),
            ))
            fig.update_layout(height=280, yaxis_title="Avg latency (ms)")
            img = render_fig(fig)
            if img:
                story.append(img)
                story.append(Spacer(1, 8))

    # ── Issues summary ─────────────────────────────────────────────────
    if findings:
        story.append(Paragraph("Detected Issues", styles["subsection"]))
        for f in findings:
            story.extend(render_grid([
                ("Tool", f["tool"]),
                ("Issue", f["issue"]),
                ("Severity", f["severity"].upper()),
                ("Evidence", f["evidence"]),
                ("Confidence", f["confidence"].upper()),
            ], styles))

    story.append(Spacer(1, 12))
    story.append(PageBreak())
    return findings
