"""Layer & Component Health section.

Replaces the former four separate diagnostics sections (layers, agents,
tools, workflow) with a single compact view: layer status grid, per-agent
score table, and per-tool health table.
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
    render_df,
)
from app.reports.diagnostics._thresholds import DiagnosticThresholds
from app.results.store import ResultStore


_STATUS_COLOR = {"healthy": CHART_GREEN, "moderate": CHART_AMBER, "critical": CHART_RED}


def build_component_health(
    story: list,
    store: ResultStore,
    styles: dict,
    thresholds: DiagnosticThresholds,
    layer_statuses: dict[str, str],
    agent_findings: list[dict],
    tool_findings: list[dict],
) -> None:
    """Build the layer & component health section."""
    story.append(Paragraph("Layer & Component Health", styles["section"]))
    story.append(Paragraph(
        "Consolidated view of each evaluation layer, per-agent reasoning scores, "
        "and per-tool reliability.",
        styles["body"],
    ))
    story.append(Spacer(1, 8))

    # ── Layer Status Grid ────────────────────────────────────────────────
    if layer_statuses:
        story.append(Paragraph("Layer Status", styles["subsection"]))
        layer_items = []
        for layer, status in layer_statuses.items():
            display = layer.replace("_", " ").title()
            colour = _STATUS_COLOR.get(status, "#5A6472")
            layer_items.append((
                display,
                f'<font color="{colour}"><b>{status.upper()}</b></font>',
            ))
        story.extend(render_grid(layer_items, styles))

    # ── Per-Agent Score Table ────────────────────────────────────────────
    if agent_findings:
        story.append(Paragraph("Agent Scores", styles["subsection"]))
        agent_rows = []
        for af in agent_findings:
            score = af.get("score")
            flag = af.get("flag", "")
            weaknesses = af.get("weaknesses", [])
            top_weakness = weaknesses[0] if weaknesses else "—"
            if isinstance(top_weakness, dict):
                top_weakness = top_weakness.get("issue", "—")
            agent_rows.append({
                "Agent": af.get("agent", "—"),
                "Score": fmt(score, 3) if score is not None else "—",
                "Flag": flag or "—",
                "Top Weakness": str(top_weakness)[:80],
            })
        if agent_rows:
            story.extend(render_df(agent_rows, styles))

    # ── Per-Tool Health Table ────────────────────────────────────────────
    tools_traces = store.load("tools_layer_traces")
    tft = store.load("tools_tft")
    kf = store.load("tools_knowledge_fidelity")

    tool_rows = []
    if isinstance(tools_traces, dict):
        sessions = tools_traces.get("sessions", [])
        tool_stats: dict[str, dict] = {}
        for sess in sessions:
            if not isinstance(sess, dict):
                continue
            for inv in sess.get("invocations", []):
                if not isinstance(inv, dict):
                    continue
                name = inv.get("tool_name", "?")
                if name not in tool_stats:
                    tool_stats[name] = {"total": 0, "ok": 0}
                tool_stats[name]["total"] += 1
                if inv.get("status") in ("success", "ok"):
                    tool_stats[name]["ok"] += 1

        # Merge TFT failure info
        tft_failures: dict[str, str] = {}
        if isinstance(tft, dict):
            session = tft.get("session_results", {})
            if isinstance(session, dict):
                for code, failure in session.get("detected_failures", {}).items():
                    if isinstance(failure, dict):
                        name = failure.get("name", code)
                        tft_failures[name] = code

        for tool_name, stats in tool_stats.items():
            total = stats["total"]
            ok = stats["ok"]
            rate = f"{ok/total*100:.0f}%" if total > 0 else "—"
            tool_rows.append({
                "Tool": tool_name,
                "Calls": str(total),
                "Success": rate,
                "Top Failure": tft_failures.get(tool_name, "—"),
            })

    if tool_rows:
        story.append(Paragraph("Tool Health", styles["subsection"]))
        story.extend(render_df(tool_rows, styles))

    if not layer_statuses and not agent_findings and not tool_rows:
        story.append(Paragraph("No component data available.", styles["body"]))

    story.append(PageBreak())
