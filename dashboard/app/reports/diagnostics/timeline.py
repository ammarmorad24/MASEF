"""Execution Timeline section.

Generates a chronological execution timeline from performance and agent
layer traces, showing when each agent started and ended, tool calls
inline, and durations.
"""

from __future__ import annotations

from datetime import datetime

from reportlab.platypus import Paragraph, Spacer, PageBreak

from app.reports.diagnostics._theme import (
    CHART_ORANGE,
    CHART_BLUE,
    CHART_GREEN,
    CHART_AMBER,
    CHART_RED,
    CHART_PURPLE,
    CHART_CYAN,
    fmt,
    short_name,
    render_grid,
    render_df,
    render_timeline_chart,
)
from app.reports.diagnostics._thresholds import DiagnosticThresholds
from app.results.store import ResultStore


_AGENT_COLORS = [CHART_ORANGE, CHART_BLUE, CHART_GREEN, CHART_AMBER, CHART_PURPLE, CHART_CYAN]


def _parse_ts(ts_str: str | None) -> float | None:
    """Parse ISO timestamp to epoch ms, returning None on failure."""
    if not ts_str:
        return None
    try:
        for pattern in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
            try:
                dt = datetime.strptime(ts_str, pattern)
                return dt.timestamp() * 1000
            except ValueError:
                continue
    except Exception:
        pass
    return None


def build_timeline(
    story: list,
    store: ResultStore,
    styles: dict,
    thresholds: DiagnosticThresholds,
) -> None:
    """Build the execution timeline section."""
    story.append(Paragraph("Execution Timeline", styles["section"]))
    story.append(Paragraph(
        "Chronological view of agent and tool execution, showing when each "
        "component started, how long it ran, and the critical path.",
        styles["body"],
    ))
    story.append(Spacer(1, 10))

    perf_traces = store.load("performance_layer_traces")
    agents_traces = store.load("agents_layer_traces")
    tools_traces = store.load("tools_layer_traces")
    latency_data = store.load("performance_latency")

    if not isinstance(perf_traces, dict) and not isinstance(agents_traces, dict):
        story.append(Paragraph(
            "No timing data available. Timeline requires performance or agent layer traces.",
            styles["body"],
        ))
        story.append(PageBreak())
        return

    # ── Extract session start time as baseline ────────────────────────
    baseline_ms = 0.0
    session_start_str = None
    if isinstance(perf_traces, dict):
        sessions = perf_traces.get("sessions", [])
        if sessions and isinstance(sessions[0], dict):
            session_start_str = sessions[0].get("start_time")
            baseline_ms = _parse_ts(session_start_str) or 0.0

    # ── Build timeline events from agent performances ─────────────────
    events: list[dict] = []
    agent_color_map: dict[str, str] = {}

    if isinstance(perf_traces, dict):
        sessions = perf_traces.get("sessions", [])
        if sessions and isinstance(sessions[0], dict):
            agent_perfs = sessions[0].get("agent_performances", {})
            # Get invocation order from agents_traces
            invocation_order = {}
            if isinstance(agents_traces, dict):
                cross_link = agents_traces.get("cross_link_index", {})
                for span_id, info in cross_link.items():
                    if isinstance(info, dict) and info.get("type") == "invocation":
                        agent = info.get("agent", "")
                        step = info.get("step", 999)
                        if agent not in invocation_order or step < invocation_order[agent]:
                            invocation_order[agent] = step

            # Sort agents by invocation order
            sorted_agents = sorted(
                agent_perfs.keys(),
                key=lambda a: invocation_order.get(a, 999),
            )

            for idx, agent_name in enumerate(sorted_agents):
                perf = agent_perfs[agent_name]
                if not isinstance(perf, dict):
                    continue
                color = _AGENT_COLORS[idx % len(_AGENT_COLORS)]
                agent_color_map[agent_name] = color

                total_ms = perf.get("total_duration_ms", 0)
                step = invocation_order.get(agent_name, idx + 1)

                # Estimate relative start from cumulative prior agents on critical path
                events.append({
                    "label": short_name(agent_name),
                    "agent": agent_name,
                    "step": step,
                    "duration_ms": total_ms,
                    "llm_calls": perf.get("llm_calls", 0),
                    "tool_calls": perf.get("tool_calls", 0),
                    "tokens": perf.get("total_tokens_total", 0),
                    "color": color,
                })

    # ── Build Gantt-style timeline using critical path data ───────────
    if isinstance(latency_data, dict):
        critical_path = latency_data.get("critical_path", [])
        per_agent_lat = latency_data.get("per_agent_latency", {})

        if critical_path and per_agent_lat:
            gantt_events = []
            running_ms = 0.0

            # Get parallel agent info from agent traces
            parallel_agents = set()
            if isinstance(agents_traces, dict):
                edges = agents_traces.get("communication_edges", [])
                for edge in edges:
                    if isinstance(edge, dict) and edge.get("edge_type") == "parallel":
                        parallel_agents.add(edge.get("target", ""))

            # Build gantt events
            placed_agents = set()
            for agent_name in critical_path:
                if agent_name in placed_agents:
                    continue
                placed_agents.add(agent_name)
                lat = per_agent_lat.get(agent_name, {})
                total_ms = lat.get("total_ms", 0)
                color = agent_color_map.get(agent_name, CHART_ORANGE)

                gantt_events.append({
                    "label": short_name(agent_name),
                    "start_ms": running_ms,
                    "end_ms": running_ms + total_ms,
                    "color": color,
                })

                # Non-parallel agents advance the timeline
                if agent_name not in parallel_agents:
                    running_ms += total_ms

            # Add parallel agents at their approximate positions
            for agent_name in per_agent_lat:
                if agent_name in placed_agents:
                    continue
                lat = per_agent_lat[agent_name]
                total_ms = lat.get("total_ms", 0)
                color = agent_color_map.get(agent_name, CHART_BLUE)
                # Place parallel agents at the start of their predecessor
                gantt_events.append({
                    "label": f"{short_name(agent_name)} (parallel)",
                    "start_ms": 0,
                    "end_ms": total_ms,
                    "color": color,
                })

            if gantt_events:
                story.append(Paragraph("Agent Execution Gantt Chart", styles["subsection"]))
                img = render_timeline_chart(gantt_events, title="Agent Execution Timeline")
                if img:
                    story.append(img)
                    story.append(Spacer(1, 8))

    # ── Tool invocation timeline ──────────────────────────────────────
    if isinstance(tools_traces, dict):
        sessions = tools_traces.get("sessions", [])
        tool_events = []
        for sess in sessions:
            if not isinstance(sess, dict):
                continue
            for inv in sess.get("invocations", []):
                if not isinstance(inv, dict):
                    continue
                start = _parse_ts(inv.get("start_time"))
                end = _parse_ts(inv.get("end_time"))
                if start is not None and end is not None and baseline_ms > 0:
                    tool_events.append({
                        "label": f"{inv.get('tool_name', '?')} ({short_name(inv.get('calling_agent', '?'))})",
                        "start_ms": start - baseline_ms,
                        "end_ms": end - baseline_ms,
                        "color": CHART_GREEN if inv.get("status") in ("success", "ok") else CHART_RED,
                    })

        if tool_events:
            story.append(Paragraph("Tool Invocation Timeline", styles["subsection"]))
            img = render_timeline_chart(tool_events, title="Tool Calls")
            if img:
                story.append(img)
                story.append(Spacer(1, 8))

    # ── Chronological event log ───────────────────────────────────────
    story.append(Paragraph("Chronological Event Log", styles["subsection"]))

    log_rows: list[dict] = []

    # Agent events
    if isinstance(agents_traces, dict):
        cross_link = agents_traces.get("cross_link_index", {})
        for span_id, info in sorted(
            cross_link.items(),
            key=lambda x: x[1].get("step", 999) if isinstance(x[1], dict) else 999,
        ):
            if not isinstance(info, dict):
                continue
            agent = info.get("agent", "—")
            step = info.get("step", "—")
            log_rows.append({
                "Step": str(step),
                "Component": short_name(agent),
                "Type": "Agent",
                "Span ID": span_id[:12],
            })

    # Tool events
    if isinstance(tools_traces, dict):
        sessions = tools_traces.get("sessions", [])
        for sess in sessions:
            if not isinstance(sess, dict):
                continue
            for inv in sess.get("invocations", []):
                if not isinstance(inv, dict):
                    continue
                dur = inv.get("duration_ms", 0)
                time_str = (inv.get("start_time", "") or "")[:19]
                log_rows.append({
                    "Step": time_str[-8:] if time_str else "—",
                    "Component": f"{inv.get('tool_name', '?')} → {short_name(inv.get('calling_agent', '?'))}",
                    "Type": "Tool",
                    "Span ID": (inv.get("span_id", "—") or "—")[:12],
                })

    if log_rows:
        story.extend(render_df(log_rows, styles, max_rows=20))

    # ── Duration summary ──────────────────────────────────────────────
    if events:
        story.append(Paragraph("Agent Duration Summary", styles["subsection"]))
        summary_rows = []
        for ev in sorted(events, key=lambda e: e.get("step", 999)):
            summary_rows.append({
                "Agent": ev["label"],
                "Duration": f"{ev['duration_ms']:,.0f} ms",
                "LLM Calls": str(ev.get("llm_calls", 0)),
                "Tool Calls": str(ev.get("tool_calls", 0)),
                "Tokens": f"{ev.get('tokens', 0):,}",
            })
        if summary_rows:
            story.extend(render_df(summary_rows, styles))

    story.append(Spacer(1, 12))
    story.append(PageBreak())
