"""
Network Influence — Agent Layer Metric

network topology governs how effectively agents can influence (or corrupt) the system.

Computes per-agent and system-level graph centrality metrics from the
communication topology, identifying:
  - Bottleneck agents (high betweenness → single points of failure/influence)
  - Hub agents         (high out-degree  → broadcast reach)
  - Authority agents   (high in-degree   → convergence points)
  - Influence capacity (how many agents each node can reach)
"""

from __future__ import annotations

from typing import Any

try:
    import networkx as nx
except ImportError:
    nx = None  # type: ignore


# -----------------------------------------------------------------
# Graph construction
# -----------------------------------------------------------------

def _build_digraph(adjacency_list: dict[str, list[str]]) -> "nx.DiGraph":
    """Build a networkx DiGraph from an adjacency list."""
    if nx is None:
        raise ImportError("networkx is required.  pip install networkx")
    G = nx.DiGraph()
    for src, targets in adjacency_list.items():
        G.add_node(src)
        for tgt in targets:
            G.add_edge(src, tgt)
    return G


# -----------------------------------------------------------------
# Per-agent metrics
# -----------------------------------------------------------------

def _compute_agent_metrics(G: "nx.DiGraph") -> dict[str, dict[str, Any]]:
    """Compute centrality metrics for every agent in the graph.

    Returns agent_name → {
        in_degree, out_degree, degree_centrality,
        betweenness_centrality, closeness_centrality,
        reachable_agents, influence_capacity
    }
    """
    nodes = list(G.nodes())
    n = len(nodes)

    # Centrality measures (normalised so they're comparable across graphs)
    in_deg  = dict(G.in_degree())
    out_deg = dict(G.out_degree())

    betweenness = nx.betweenness_centrality(G, normalized=True)
    closeness   = nx.closeness_centrality(G)

    # Reachability: how many other agents can this node reach?
    reachable: dict[str, int] = {}
    for node in nodes:
        reachable[node] = len(nx.descendants(G, node))

    agents: dict[str, dict[str, Any]] = {}
    for node in nodes:
        influence_cap = reachable[node] / (n - 1) if n > 1 else 0.0
        agents[node] = {
            "in_degree":              in_deg[node],
            "out_degree":             out_deg[node],
            "betweenness_centrality": round(betweenness[node], 4),
            "closeness_centrality":   round(closeness[node], 4),
            "reachable_agents":       reachable[node],
            "influence_capacity":     round(influence_cap, 4),
        }
    return agents


# -----------------------------------------------------------------
# System-level metrics
# -----------------------------------------------------------------

def _classify_topology(G: "nx.DiGraph") -> str:
    """Heuristic topology classification.

    Returns one of:
        star, chain, tree, complete, dag, cyclic, single, unknown
    """
    n = G.number_of_nodes()
    m = G.number_of_edges()

    if n <= 1:
        return "single"

    U = G.to_undirected()

    # Complete: every pair connected in at least one direction
    max_edges = n * (n - 1)
    if m == max_edges:
        return "complete"

    # Star: one node with edges to all others, no other edges
    for node in G.nodes():
        if G.out_degree(node) == n - 1 and G.in_degree(node) == 0:
            others_out = all(G.out_degree(o) == 0 for o in G.nodes() if o != node)
            if others_out:
                return "star"

    # Chain (path): each node ≤1 in-edge, ≤1 out-edge, connected
    if all(G.in_degree(v) <= 1 and G.out_degree(v) <= 1 for v in G.nodes()):
        if nx.is_weakly_connected(G):
            return "chain"

    # Check for cycles
    if nx.is_directed_acyclic_graph(G):
        # Tree: DAG and the undirected version is a tree
        if nx.is_tree(U):
            return "tree"
        return "dag"

    return "cyclic"


def _system_level(G: "nx.DiGraph",
                  agent_metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute system-level topology summary.

    Includes density, diameter, topology class, and the top bottleneck /
    hub / authority agents.
    """
    n = G.number_of_nodes()
    m = G.number_of_edges()

    density = nx.density(G)

    # Diameter on the weakly connected component (if connected)
    try:
        if nx.is_weakly_connected(G):
            diameter = nx.diameter(G.to_undirected())
        else:
            # Longest component diameter
            diameter = max(
                nx.diameter(G.subgraph(c).to_undirected())
                for c in nx.weakly_connected_components(G)
            )
    except nx.NetworkXError:
        diameter = None

    topology = _classify_topology(G)

    # Top bottleneck (highest betweenness)
    bottleneck = max(agent_metrics, key=lambda a: agent_metrics[a]["betweenness_centrality"])
    # Top hub (highest out-degree)
    hub = max(agent_metrics, key=lambda a: agent_metrics[a]["out_degree"])
    # Top authority (highest in-degree)
    authority = max(agent_metrics, key=lambda a: agent_metrics[a]["in_degree"])
    # Top influence (highest influence_capacity)
    influencer = max(agent_metrics, key=lambda a: agent_metrics[a]["influence_capacity"])

    return {
        "node_count":    n,
        "edge_count":    m,
        "density":       round(density, 4),
        "diameter":      diameter,
        "topology_class": topology,
        "is_dag":        nx.is_directed_acyclic_graph(G),
        "weakly_connected": nx.is_weakly_connected(G),
        "top_bottleneck": bottleneck,
        "top_hub":        hub,
        "top_authority":  authority,
        "top_influencer": influencer,
    }


# -----------------------------------------------------------------
# Main entry point
# -----------------------------------------------------------------

def compute_network_influence(
    agent_layer_result: dict,
) -> dict[str, Any]:
    """Compute network-influence metrics for the full agent communication graph.

    Parameters
    ----------
    agent_layer_result : dict
        The full Agent Layer JSON (``AgentLayerResult.to_dict()``).

    Returns
    -------
    dict with:
        - agent_metrics : per-agent centrality & influence scores
        - system        : system-level topology summary
    """
    adj = agent_layer_result.get("adjacency_list", {})
    if not adj:
        return {"error": "No adjacency_list found in agent layer result."}

    G = _build_digraph(adj)

    if G.number_of_nodes() == 0:
        return {"error": "Empty communication graph."}

    agent_metrics = _compute_agent_metrics(G)
    system = _system_level(G, agent_metrics)

    return {
        "agent_metrics": agent_metrics,
        "system":        system,
    }


def compute_session_network_influence(
    agent_layer_result: dict,
    session_index: int = 0,
) -> dict[str, Any]:
    result = compute_network_influence(agent_layer_result)
    sessions = agent_layer_result.get("sessions", [])
    if 0 <= session_index < len(sessions):
        result["session_id"] = sessions[session_index].get("session_id")
    return result
