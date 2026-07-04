"""Execution & Communication section.

Merges the former timeline and communication sections into a single
compact view: summary grid, Gantt chart, and Sankey diagram.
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
    render_timeline_chart,
    render_sankey,
)
from app.reports.diagnostics._thresholds import DiagnosticThresholds
from app.results.store import ResultStore

_AGENT_COLORS = [CHART_ORANGE, CHART_BLUE, CHART_GREEN, CHART_AMBER, CHART_PURPLE, CHART_CYAN]


def build_execution_view(
    story: list,
    store: ResultStore,
    styles: dict,
    thresholds: DiagnosticThresholds,
) -> None:
    """Build the execution & communication section."""
    story.append(Paragraph("Execution & Communication", styles["section"]))
    story.append(Paragraph(
        "Agent execution timeline, communication topology, and information flow.",
        styles["body"],
    ))
    story.append(Spacer(1, 8))

    agents_traces = store.load("agents_layer_traces")
    perf_traces = store.load("performance_layer_traces")
    latency_data = store.load("performance_latency")
    network = store.load("agents_network_influence")
    loops = store.load("agents_loop_detection")

    # ── Compact summary grid ─────────────────────────────────────────────
    summary_items = []

    if isinstance(latency_data, dict):
        summary_items.append(("E2E Latency", f"{fmt(latency_data.get('e2e_latency_ms'), 0)} ms"))
        summary_items.append(("Parallelism", fmt(latency_data.get("parallelism_ratio"))))

    if isinstance(agents_traces, dict):
        edges = agents_traces.get("communication_edges", [])
        total_edges = len(edges)
        traversed = sum(1 for e in edges if isinstance(e, dict) and e.get("traversed"))
        summary_items.append(("Total Handoffs", str(total_edges)))
        summary_items.append(("Traversed", str(traversed)))

    if isinstance(loops, dict):
        sessions = loops.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            cycle_count = session.get("cycle_count", 0)
            summary_items.append(("Cycles", str(cycle_count)))

    if isinstance(network, dict):
        sessions = network.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            system_m = session.get("system", {})
            bottleneck = system_m.get("top_bottleneck", "—")
            summary_items.append(("Bottleneck", short_name(bottleneck) if bottleneck else "—"))
            summary_items.append(("Topology", system_m.get("topology_class", "—").title()))

    if isinstance(agents_traces, dict):
        entry = agents_traces.get("entry_point", "—")
        terminals = agents_traces.get("terminal_agents", [])
        if entry:
            summary_items.append(("Entry Point", short_name(entry)))
        if terminals:
            summary_items.append(("Terminal", ", ".join(short_name(a) for a in terminals)))

    if summary_items:
        story.extend(render_grid(summary_items, styles))

    # ── Gantt chart ──────────────────────────────────────────────────────
    gantt_events = []
    if isinstance(latency_data, dict):
        critical_path = latency_data.get("critical_path", [])
        per_agent_lat = latency_data.get("per_agent_latency", {})

        if critical_path and per_agent_lat:
            # Determine parallel agents
            parallel_agents = set()
            if isinstance(agents_traces, dict):
                for edge in agents_traces.get("communication_edges", []):
                    if isinstance(edge, dict) and edge.get("edge_type") == "parallel":
                        parallel_agents.add(edge.get("target", ""))

            running_ms = 0.0
            placed = set()
            for idx, agent_name in enumerate(critical_path):
                if agent_name in placed:
                    continue
                placed.add(agent_name)
                lat = per_agent_lat.get(agent_name, {})
                total_ms = lat.get("total_ms", 0)
                color = _AGENT_COLORS[idx % len(_AGENT_COLORS)]
                gantt_events.append({
                    "label": short_name(agent_name),
                    "start_ms": running_ms,
                    "end_ms": running_ms + total_ms,
                    "color": color,
                })
                if agent_name not in parallel_agents:
                    running_ms += total_ms

            # Non-critical-path agents at position 0
            for agent_name in per_agent_lat:
                if agent_name in placed:
                    continue
                lat = per_agent_lat[agent_name]
                total_ms = lat.get("total_ms", 0)
                gantt_events.append({
                    "label": f"{short_name(agent_name)} (parallel)",
                    "start_ms": 0,
                    "end_ms": total_ms,
                    "color": CHART_BLUE,
                })

    if gantt_events:
        story.append(Paragraph("Execution Timeline", styles["subsection"]))
        img = render_timeline_chart(gantt_events, title="Agent Execution Timeline")
        if img:
            story.append(img)
            story.append(Spacer(1, 8))

    # ── Sankey diagram ───────────────────────────────────────────────────
    if isinstance(agents_traces, dict):
        profiles = agents_traces.get("agent_profiles", {})
        edges = agents_traces.get("communication_edges", [])
        agent_names = list(profiles.keys())

        if agent_names and edges:
            agent_idx = {name: i for i, name in enumerate(agent_names)}
            sources = []
            targets = []
            values = []
            for edge in edges:
                if not isinstance(edge, dict):
                    continue
                src = edge.get("source", "")
                tgt = edge.get("target", "")
                if src in agent_idx and tgt in agent_idx:
                    sources.append(agent_idx[src])
                    targets.append(agent_idx[tgt])
                    values.append(2 if edge.get("traversed") else 1)

            if sources:
                story.append(Paragraph("Communication Flow", styles["subsection"]))
                labels = [short_name(a) for a in agent_names]
                img = render_sankey(
                    sources, targets, values, labels,
                    title="Agent Communication Flow",
                )
                if img:
                    story.append(img)
                    story.append(Spacer(1, 8))

    if not gantt_events and not summary_items:
        story.append(Paragraph("No execution or communication data available.", styles["body"]))

    story.append(PageBreak())
