"""Agent communication graph — interactive Plotly network from REAL trace data."""

from __future__ import annotations

import math
from typing import Any

import plotly.graph_objects as go
import streamlit as st

try:
    import networkx as nx
except ImportError:
    nx = None  # type: ignore[assignment]


def _build_graph_from_traces(traces_data: dict) -> Any | None:
    """Build a NetworkX DiGraph from agents_layer_traces.json communication_edges."""
    if nx is None:
        return None

    edges = traces_data.get("communication_edges", [])
    profiles = traces_data.get("agent_profiles", {})
    if not edges and not profiles:
        return None

    G = nx.DiGraph()

    # Add nodes from agent_profiles
    for agent_name, profile in profiles.items():
        G.add_node(
            agent_name,
            description=profile.get("description", ""),
            tools=profile.get("tools_bound", []),
            node=profile.get("framework_node", ""),
        )

    # Add edges from communication_edges (the REAL graph)
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        src = edge.get("source", "")
        tgt = edge.get("target", "")
        if src and tgt:
            G.add_edge(
                src,
                tgt,
                edge_type=edge.get("edge_type", "sequential"),
                condition=edge.get("condition", ""),
                traversed=edge.get("traversed", False),
            )

    return G


def _build_graph_from_metrics(network_data: dict) -> Any | None:
    """Fallback: build graph from agents_network_influence session data."""
    if nx is None:
        return None
    session = None
    for sr in network_data.get("session_results", []):
        if isinstance(sr, dict) and "agent_metrics" in sr:
            session = sr
            break
    if session is None:
        return None

    G = nx.DiGraph()
    agent_metrics = session.get("agent_metrics", {})
    for agent, metrics in agent_metrics.items():
        G.add_node(agent, **metrics)

    system = session.get("system", {})
    hub = system.get("top_hub")
    receivers = [a for a, d in agent_metrics.items() if d.get("in_degree", 0) > 0]
    if hub and hub in G.nodes:
        for recv in receivers:
            if recv != hub:
                G.add_edge(hub, recv)

    return G


def _hierarchical_layout(G: Any, entry: str | None = None) -> dict:
    """Compute a top-down hierarchical layout using BFS layers from entry point."""
    if entry is None or entry not in G.nodes:
        # Try to find entry by in_degree == 0
        entries = [n for n in G.nodes if G.in_degree(n) == 0]
        entry = entries[0] if entries else list(G.nodes)[0]

    layers: dict[str, int] = {}
    queue = [entry]
    layers[entry] = 0
    while queue:
        node = queue.pop(0)
        for succ in G.successors(node):
            if succ not in layers:
                layers[succ] = layers[node] + 1
                queue.append(succ)

    # Assign any unvisited nodes
    max_layer = max(layers.values()) if layers else 0
    for n in G.nodes:
        if n not in layers:
            max_layer += 1
            layers[n] = max_layer

    # Group by layer
    by_layer: dict[int, list[str]] = {}
    for n, l in layers.items():
        by_layer.setdefault(l, []).append(n)

    pos = {}
    for layer_idx, nodes in by_layer.items():
        width = len(nodes)
        for i, n in enumerate(nodes):
            x = (i - (width - 1) / 2) * 1.5
            y = -layer_idx * 1.5
            pos[n] = (x, y)

    return pos


def _edge_color(edge_type: str, traversed: bool) -> str:
    """Pick edge color based on type and traversal."""
    if not traversed:
        return "#545E6B"  # faint grey for untraversed
    return {
        "parallel": "#5B8DEF",      # blue
        "sequential": "#F2924A",    # orange
        "conditional": "#D9A441",   # amber
    }.get(edge_type, "#8A94A3")


def _edge_dash(edge_type: str, traversed: bool) -> str:
    if not traversed:
        return "dot"
    if edge_type == "conditional":
        return "dash"
    return "solid"


def _eval_bezier(p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float], t: float) -> tuple[float, float]:
    """Evaluate a quadratic Bezier curve at parameter t."""
    x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t ** 2 * p2[0]
    y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t ** 2 * p2[1]
    return x, y


def _get_control_point(p0: tuple[float, float], p2: tuple[float, float], offset_distance: float) -> tuple[float, float]:
    """Calculate quadratic Bezier control point P1 at perpendicular offset."""
    mx = (p0[0] + p2[0]) / 2
    my = (p0[1] + p2[1]) / 2
    dx = p2[0] - p0[0]
    dy = p2[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-9:
        return mx, my + offset_distance
    # Perpendicular vector
    nx = -dy / dist
    ny = dx / dist
    return mx + nx * offset_distance, my + ny * offset_distance


def render_agent_graph(
    network_data: dict | None,
    coalition_data: dict | None = None,
    traces_data: dict | None = None,
) -> None:
    """Render an interactive Plotly agent communication graph.

    Prefers the REAL graph from agents_layer_traces.json (traces_data),
    falling back to network_influence metrics if traces are unavailable.
    """
    if nx is None:
        st.warning("networkx not installed — cannot render agent graph.")
        return

    # Try real graph first, then fallback
    G = None
    entry_point = None
    if traces_data and isinstance(traces_data, dict):
        G = _build_graph_from_traces(traces_data)
        entry_point = traces_data.get("entry_point")

    if (G is None or len(G.nodes) == 0) and network_data:
        G = _build_graph_from_metrics(network_data)

    if G is None or len(G.nodes) == 0:
        st.markdown(
            "<span class='masef-status-warn'>No agent graph data available.</span>",
            unsafe_allow_html=True,
        )
        return

    # Use hierarchical layout (top-down flow from entry)
    pos = _hierarchical_layout(G, entry_point)

    fig = go.Figure()

    # Draw edges with curves where reverse counterpart exists to prevent overlapping
    for u, v, data in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        traversed = data.get("traversed", True)
        edge_type = data.get("edge_type", "sequential")
        color = _edge_color(edge_type, traversed)
        dash = _edge_dash(edge_type, traversed)
        condition = data.get("condition", "")
        width = 2.5 if traversed else 1.2

        has_reverse = G.has_edge(v, u)

        if u == v:
            # Self loop
            loop_x = [x0, x0 + 0.2, x0 + 0.3, x0, x0 - 0.3, x0 - 0.2, x0]
            loop_y = [y0, y0 + 0.2, y0 + 0.4, y0 + 0.5, y0 + 0.4, y0 + 0.2, y0]
            fig.add_trace(go.Scatter(
                x=loop_x,
                y=loop_y,
                mode="lines",
                line=dict(width=width, color=color, dash=dash),
                hoverinfo="text",
                hovertext=f"{u.replace('_agent','')} self loop",
                showlegend=False,
            ))
            fig.add_annotation(
                x=x0, y=y0,
                ax=x0 - 0.1, ay=y0 + 0.2,
                xref="x", yref="y",
                axref="x", ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.2,
                arrowwidth=width,
                arrowcolor=color,
            )
        elif has_reverse:
            # Bidirectional edge — curve it!
            # Offset distance depends on alphabetical order to separate them
            offset = 0.22 if u < v else -0.22
            p0 = (x0, y0)
            p2 = (x1, y1)
            p1 = _get_control_point(p0, p2, offset)

            # Sample bezier curve points
            bezier_x = []
            bezier_y = []
            num_steps = 15
            for i in range(num_steps + 1):
                t = i / num_steps
                bx, by = _eval_bezier(p0, p1, p2, t)
                bezier_x.append(bx)
                bezier_y.append(by)

            fig.add_trace(go.Scatter(
                x=bezier_x,
                y=bezier_y,
                mode="lines",
                line=dict(width=width, color=color, dash=dash),
                hoverinfo="text",
                hovertext=f"{u.replace('_agent','')} → {v.replace('_agent','')}<br>Type: {edge_type}<br>Traversed: {traversed}<br>{condition}",
                showlegend=False,
            ))

            # Arrow pointing along tangent entering target
            ax_x, ax_y = _eval_bezier(p0, p1, p2, 0.86)
            fig.add_annotation(
                x=x1, y=y1,
                ax=ax_x, ay=ax_y,
                xref="x", yref="y",
                axref="x", ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.4,
                arrowwidth=width,
                arrowcolor=color,
                opacity=0.9 if traversed else 0.4,
            )
        else:
            # Single straight line edge
            fig.add_trace(go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line=dict(width=width, color=color, dash=dash),
                hoverinfo="text",
                hovertext=f"{u.replace('_agent','')} → {v.replace('_agent','')}<br>Type: {edge_type}<br>Traversed: {traversed}<br>{condition}",
                showlegend=False,
            ))

            # Straight line arrow annotation pointing toward target
            fig.add_annotation(
                x=x1, y=y1,
                ax=x0, ay=y0,
                xref="x", yref="y",
                axref="x", ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.4,
                arrowwidth=width,
                arrowcolor=color,
                opacity=0.9 if traversed else 0.4,
            )

    # Draw nodes
    node_x, node_y, node_text, node_hover, node_colors, node_sizes = [], [], [], [], [], []
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)

        data = G.nodes[node]
        short = node.replace("_agent", "").replace("_", " ").title()
        node_text.append(short)

        tools = data.get("tools", [])
        desc = data.get("description", "")
        tools_str = ", ".join(tools) if tools else "none"
        hover = f"<b>{short}</b><br>{desc}<br>Tools: {tools_str}"
        node_hover.append(hover)

        # Color by role
        is_entry = (G.in_degree(node) == 0)
        is_terminal = (G.out_degree(node) == 0)
        if is_entry:
            node_colors.append("#F2924A")  # orange - entry
            node_sizes.append(30)
        elif is_terminal:
            node_colors.append("#4FBF8B")  # green - terminal
            node_sizes.append(26)
        elif tools:
            node_colors.append("#5B8DEF")  # blue - has tools
            node_sizes.append(24)
        else:
            node_colors.append("#EDEFF2")  # white - processing
            node_sizes.append(24)

    fig.add_trace(go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        hoverinfo="text",
        hovertext=node_hover,
        text=node_text,
        textposition="top center",
        textfont=dict(size=11, color="#EDEFF2", family="IBM Plex Sans"),
        marker=dict(
            size=node_sizes,
            color=node_colors,
            line=dict(width=2, color="#232C37"),
        ),
        showlegend=False,
    ))

    fig.update_layout(
        showlegend=False,
        hovermode="closest",
        margin=dict(b=10, l=10, r=10, t=10),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=450,
    )

    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # Legend
    st.markdown(
        "<span style='font-size:11px;color:var(--text-muted);'>"
        "● <span style='color:#F2924A'>Entry</span> &nbsp; "
        "● <span style='color:#4FBF8B'>Terminal</span> &nbsp; "
        "● <span style='color:#5B8DEF'>Has tools</span> &nbsp; "
        "● <span style='color:#EDEFF2'>Processing</span> &nbsp;&nbsp;|&nbsp;&nbsp; "
        "<span style='color:#F2924A'>━</span> sequential &nbsp; "
        "<span style='color:#5B8DEF'>━</span> parallel &nbsp; "
        "<span style='color:#D9A441'>╌</span> conditional &nbsp; "
        "<span style='color:#545E6B'>⋯</span> not traversed"
        "</span>",
        unsafe_allow_html=True,
    )

    # System stats from network data
    if network_data:
        session = None
        for sr in network_data.get("session_results", []):
            if isinstance(sr, dict) and "system" in sr:
                session = sr
                break
        if session:
            system = session.get("system", {})
            cols = st.columns(4)
            stat_items = [
                ("Topology", system.get("topology_class", "—")),
                ("Density", f"{system.get('density', 0):.3f}"),
                ("DAG", "yes" if system.get("is_dag") else "no"),
                ("Diameter", str(system.get("diameter", "—"))),
            ]
            for col, (label, val) in zip(cols, stat_items):
                col.metric(label, val)
