"""Communication Analysis section.

Analyses the agent communication topology: handoff counts, fan-out/fan-in
patterns, longest communication chains, dead-end nodes, repeated cycles,
centrality metrics, and bottleneck agents.
"""

from __future__ import annotations

from reportlab.platypus import Paragraph, Spacer, PageBreak

from app.reports.diagnostics._theme import (
    CHART_ORANGE,
    CHART_BLUE,
    CHART_GREEN,
    CHART_AMBER,
    CHART_RED,
    CHART_PURPLE,
    fmt,
    short_name,
    render_grid,
    render_df,
    render_fig,
    render_heatmap,
    render_sankey,
)
from app.reports.diagnostics._thresholds import DiagnosticThresholds
from app.results.store import ResultStore


def build_communication_analysis(
    story: list,
    store: ResultStore,
    styles: dict,
    thresholds: DiagnosticThresholds,
) -> None:
    """Build the communication analysis section."""
    story.append(Paragraph("Communication Analysis", styles["section"]))
    story.append(Paragraph(
        "Analysis of agent communication topology, handoff patterns, "
        "information flow bottlenecks, and graph structure.",
        styles["body"],
    ))
    story.append(Spacer(1, 10))

    agents_traces = store.load("agents_layer_traces")
    network = store.load("agents_network_influence")
    loops = store.load("agents_loop_detection")

    if not isinstance(agents_traces, dict):
        story.append(Paragraph(
            "No agent trace data available for communication analysis.",
            styles["body"],
        ))
        story.append(PageBreak())
        return

    edges = agents_traces.get("communication_edges", [])
    adjacency = agents_traces.get("adjacency_list", {})
    entry_point = agents_traces.get("entry_point", "—")
    terminal_agents = agents_traces.get("terminal_agents", [])
    profiles = agents_traces.get("agent_profiles", {})
    agent_names = list(profiles.keys())

    # ── Handoff Analysis ──────────────────────────────────────────────
    total_edges = len(edges)
    traversed_edges = sum(1 for e in edges if isinstance(e, dict) and e.get("traversed"))
    parallel_edges = sum(1 for e in edges if isinstance(e, dict) and e.get("edge_type") == "parallel")
    conditional_edges = sum(1 for e in edges if isinstance(e, dict) and e.get("edge_type") == "conditional")
    sequential_edges = sum(1 for e in edges if isinstance(e, dict) and e.get("edge_type") == "sequential")

    story.append(Paragraph("Handoff Statistics", styles["subsection"]))
    story.extend(render_grid([
        ("Total Communication Edges", str(total_edges)),
        ("Traversed Edges", str(traversed_edges)),
        ("Untraversed Edges", str(total_edges - traversed_edges)),
        ("Parallel Edges (fan-out)", str(parallel_edges)),
        ("Sequential Edges", str(sequential_edges)),
        ("Conditional Edges", str(conditional_edges)),
    ], styles))

    # ── Fan-out / Fan-in ──────────────────────────────────────────────
    story.append(Paragraph("Fan-Out / Fan-In Pattern", styles["subsection"]))

    fan_out = {}
    fan_in = {}
    for agent in agent_names:
        out_targets = adjacency.get(agent, [])
        fan_out[agent] = len(out_targets)
        for target in out_targets:
            fan_in[target] = fan_in.get(target, 0) + 1

    fan_rows = []
    for agent in agent_names:
        fo = fan_out.get(agent, 0)
        fi = fan_in.get(agent, 0)
        role = []
        if agent == entry_point:
            role.append("Entry")
        if agent in terminal_agents:
            role.append("Terminal")
        if fo > 1:
            role.append(f"Fan-out({fo})")
        if fi > 1:
            role.append(f"Fan-in({fi})")
        if fi == 0 and agent != entry_point:
            role.append("Orphan")
        if fo == 0 and agent not in terminal_agents:
            role.append("Dead-end")

        fan_rows.append({
            "Agent": short_name(agent),
            "Fan-Out": str(fo),
            "Fan-In": str(fi),
            "Role": ", ".join(role) if role else "Relay",
        })

    if fan_rows:
        story.extend(render_df(fan_rows, styles))

    # ── Dead-End & Orphan Detection ───────────────────────────────────
    dead_ends = [a for a in agent_names if fan_out.get(a, 0) == 0 and a not in terminal_agents]
    orphans = [a for a in agent_names if fan_in.get(a, 0) == 0 and a != entry_point]

    if dead_ends or orphans:
        story.append(Paragraph("Communication Issues", styles["subsection"]))
        if dead_ends:
            story.extend(render_grid([
                ("Dead-End Agents", ", ".join(short_name(a) for a in dead_ends)),
            ], styles))
            story.append(Paragraph(
                "Dead-end agents have no outgoing edges but are not terminal agents. "
                "Their output may not reach the final pipeline stage.",
                styles["body"],
            ))
        if orphans:
            story.extend(render_grid([
                ("Orphan Agents", ", ".join(short_name(a) for a in orphans)),
            ], styles))

    # ── Longest Communication Chain ───────────────────────────────────
    story.append(Paragraph("Communication Chains", styles["subsection"]))

    def _find_longest_path(adj: dict, start: str, visited: set | None = None) -> list[str]:
        if visited is None:
            visited = set()
        if start in visited:
            return [start]
        visited.add(start)
        longest = [start]
        for target in adj.get(start, []):
            path = [start] + _find_longest_path(adj, target, visited.copy())
            if len(path) > len(longest):
                longest = path
        return longest

    longest_chain = _find_longest_path(adjacency, entry_point) if entry_point else []
    story.extend(render_grid([
        ("Longest Chain Length", str(len(longest_chain))),
        ("Longest Chain", " → ".join(short_name(a) for a in longest_chain) if longest_chain else "—"),
        ("Entry Point", short_name(entry_point) if entry_point else "—"),
        ("Terminal Agents", ", ".join(short_name(a) for a in terminal_agents) if terminal_agents else "—"),
    ], styles))

    # ── Cycle Analysis ────────────────────────────────────────────────
    if isinstance(loops, dict):
        sessions = loops.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            has_cycles = session.get("has_cycles", False)
            cycle_count = session.get("cycle_count", 0)

            story.append(Paragraph("Cycle Analysis", styles["subsection"]))
            story.extend(render_grid([
                ("Has Cycles", "Yes" if has_cycles else "No"),
                ("Cycle Count", str(cycle_count)),
                ("Total Handoffs", str(session.get("total_handoffs", 0))),
            ], styles))

            if has_cycles:
                cycles = session.get("detected_cycles", [])
                if cycles:
                    for i, cycle in enumerate(cycles[:3]):
                        if isinstance(cycle, list):
                            story.append(Paragraph(
                                f"Cycle {i+1}: {' → '.join(short_name(a) for a in cycle)}",
                                styles["mono"],
                            ))
                story.append(Spacer(1, 4))

    # ── Centrality Analysis ───────────────────────────────────────────
    if isinstance(network, dict):
        sessions = network.get("session_results", [])
        if sessions:
            session = sessions[0] if isinstance(sessions[0], dict) else {}
            agent_metrics = session.get("agent_metrics", {})
            system_metrics = session.get("system", {})

            story.append(Paragraph("Network Centrality", styles["subsection"]))

            # System-level metrics
            story.extend(render_grid([
                ("Nodes", str(system_metrics.get("node_count", 0))),
                ("Edges", str(system_metrics.get("edge_count", 0))),
                ("Density", fmt(system_metrics.get("density"))),
                ("Diameter", str(system_metrics.get("diameter", 0))),
                ("Topology", system_metrics.get("topology_class", "—").title()),
                ("Is DAG", "Yes" if system_metrics.get("is_dag") else "No"),
                ("Top Bottleneck", short_name(system_metrics.get("top_bottleneck", "—"))),
                ("Top Authority", short_name(system_metrics.get("top_authority", "—"))),
                ("Top Broadcaster", short_name(system_metrics.get("top_broadcast", "—"))),
            ], styles))

            # Per-agent centrality table
            if agent_metrics:
                story.append(Paragraph("Per-Agent Centrality Metrics", styles["subsection"]))
                centrality_rows = []
                for agent, metrics in agent_metrics.items():
                    if not isinstance(metrics, dict):
                        continue
                    centrality_rows.append({
                        "Agent": short_name(agent),
                        "Degree": fmt(metrics.get("degree_centrality")),
                        "Between.": fmt(metrics.get("betweenness_centrality")),
                        "Close.": fmt(metrics.get("closeness_centrality")),
                        "Broadcast": fmt(metrics.get("broadcast_influence")),
                    })
                if centrality_rows:
                    story.extend(render_df(centrality_rows, styles))

            # Bottleneck identification
            bottleneck_agents = []
            for agent, metrics in agent_metrics.items():
                if not isinstance(metrics, dict):
                    continue
                bc = metrics.get("betweenness_centrality", 0)
                dc = metrics.get("degree_centrality", 0)
                if bc > 0.2 or dc > 0.6:
                    bottleneck_agents.append((agent, bc, dc))

            if bottleneck_agents:
                story.append(Paragraph("Bottleneck Agents", styles["subsection"]))
                for agent, bc, dc in bottleneck_agents:
                    story.extend(render_grid([
                        ("Agent", short_name(agent)),
                        ("Betweenness Centrality", fmt(bc)),
                        ("Degree Centrality", fmt(dc)),
                        ("Assessment", (
                            "High betweenness = information must flow through this agent. "
                            "Failure or slowness here blocks the entire pipeline."
                            if bc > 0.2 else
                            "High degree = many connections. This agent coordinates multiple others."
                        )),
                    ], styles))

    # ── Communication Sankey Diagram ──────────────────────────────────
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

    story.append(Spacer(1, 12))
    story.append(PageBreak())
