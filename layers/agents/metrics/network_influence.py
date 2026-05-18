"""
Network Influence — Agent Layer Metric
=======================================

Overview
--------
This module quantifies how effectively each agent can influence (or corrupt)
the rest of the multi-agent system based purely on the **communication topology**
— who talks to whom, and how reliably.

The central question answered is:
    "If an agent sends a message, how far does its influence actually reach,
     and how much does it depend on bottleneck intermediaries to get there?"

Algorithm Pipeline
------------------
1. **Graph Construction**
   The adjacency list (agent_name → [target_agent, ...]) is validated and
   converted into a directed graph (DiGraph) where nodes are agents and
   edges are directed communication channels.

2. **Per-Agent Metrics**  (see ``_compute_agent_metrics``)

   For each agent the following are computed:

   - ``in_degree``  / ``out_degree``
       Raw counts of incoming / outgoing edges.
       out_degree = how many agents this agent directly talks to.
       in_degree  = how many agents directly talk to this agent.

   - ``degree_centrality``
       Normalised combined degree: (in + out) / (2 * (n-1)).
       Comparable across graphs of different sizes.

   - ``betweenness_centrality``
       Fraction of all shortest paths in the graph that pass through
       this agent. High value → single point of failure / control.
       Normalised to [0, 1].

   - ``closeness_centrality``
       How close this agent is (on average) to all others via shortest
       paths. High value → can receive information quickly from anywhere.

   - ``broadcast_influence``  (custom metric — see ``_broadcast_influence``)
       Measures how *reliably* an agent can broadcast to others, discounting
       paths that depend on high-betweenness bottleneck nodes.
       Range: [0.0, 1.0].  0.0 = no reachable targets.  1.0 = reaches all
       agents directly with no bottleneck dependency.

   - ``clustering_coefficient``
       Fraction of an agent's neighbours that are also connected to each
       other (computed on the undirected projection). Measures local
       communication density / coalition tendency.

   - ``reachable_agents``
       Count of agents reachable from this node via directed paths
       (i.e. descendants in the DiGraph). Does not include self.

3. **System-Level Summary**  (see ``_system_level``)

   - ``density``         : edges / max_possible_edges.
   - ``diameter``        : longest shortest path (max over components).
   - ``topology_class``  : heuristic label — star_out, star_in, chain,
                           tree, ring, dag, cyclic, complete, single, unknown.
   - ``is_dag``          : True if no directed cycles exist.
   - ``weakly_connected``: True if the graph is connected ignoring direction.
   - ``reciprocity``     : fraction of edges that are bidirectional.
   - ``top_bottleneck``  : agent with highest betweenness_centrality.
   - ``top_authority``   : agent with highest in_degree.
   - ``top_broadcast``   : agent with highest broadcast_influence score.

Broadcast Influence — Design Rationale
---------------------------------------
Standard reachability (``reachable_agents``) counts *how many* agents can
be reached but ignores *how reliable* those paths are.  An agent that can
only reach others by routing through a bottleneck node has fragile influence
— if the bottleneck is compromised or removed, influence collapses.

``broadcast_influence`` penalises such paths:

    score(node) = Σ_{t ∈ descendants(node)}  1 / (1 + bottleneck_load(path))
                  ─────────────────────────────────────────────────────────────
                                        (n - 1)

    where  bottleneck_load(path) = Σ betweenness(v)  for v in path[1:-1]

A direct edge to a target contributes 1.0 (no intermediaries).
A path through a high-betweenness node contributes much less than 1.0.
Unreachable targets contribute 0.0 (no-path exception caught silently).

Why not PageRank or HITS?
--------------------------
- **PageRank** measures *received* authority (how trusted you are by others).
  In an influence/corruption analysis we care about *sent* influence.
  The orchestrator in a star topology would score lowest — backwards.

- **HITS hub score** is directionally better (measures pointing to good
  authorities) but collapses to zero for source nodes in DAG-like structures,
  giving nonsensical 0.0 scores to the most structurally dominant agents.

- **broadcast_influence** is purpose-built: it directly answers "how much
  of the network can this agent reliably influence?" using graph structure
  and path quality together.

Dependencies
------------
- networkx >= 2.6  (``pip install networkx``)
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

def _validate_adjacency_list(adj: dict[str, list[str]]) -> None:
    """Validate adjacency list structure.

    Raises ValueError on invalid input.
    """
    if not isinstance(adj, dict):
        raise ValueError("adjacency_list must be a dict[str, list[str]]")

    for src, targets in adj.items():
        if not isinstance(src, str):
            raise ValueError(f"Node name must be str, got {type(src).__name__}: {src}")
        if not isinstance(targets, list):
            raise ValueError(f"Adjacency list for '{src}' must be a list, got {type(targets).__name__}")
        for tgt in targets:
            if not isinstance(tgt, str):
                raise ValueError(f"Target node must be str, got {type(tgt).__name__}: {tgt}")
            if tgt == src:
                # Self-loops are allowed but worth logging
                pass


def _build_digraph(adjacency_list: dict[str, list[str]]) -> "nx.DiGraph":
    """Build a networkx DiGraph from an adjacency list."""
    if nx is None:
        raise ImportError("networkx is required.  pip install networkx")

    _validate_adjacency_list(adjacency_list)

    G = nx.DiGraph()
    for src, targets in adjacency_list.items():
        G.add_node(src)
        for tgt in targets:
            G.add_edge(src, tgt)
    return G


# -----------------------------------------------------------------
# Per-agent metrics
# -----------------------------------------------------------------

def _broadcast_influence(G: "nx.DiGraph", node: str, betweenness: dict[str, float]) -> dict[str, float]:
    """Measure how reliably an agent can broadcast to others.

    Reachability is weighted by path quality: paths through high-betweenness
    bottleneck nodes are penalised (less reliable influence).
    """
    n = G.number_of_nodes()
    if n <= 1:
        return {"broadcast_influence": 0.0, "avg_path_length": 0.0, "avg_bottleneck_load": 0.0}

    path_weights = []
    path_lengths = []
    bottleneck_loads = []
    
    descendants = nx.descendants(G, node)
    if not descendants:
        return {"broadcast_influence": 0.0, "avg_path_length": 0.0, "avg_bottleneck_load": 0.0}

    for target in descendants:
        try:
            path = nx.shortest_path(G, node, target)
            path_lengths.append(len(path) - 1)
            intermediates = path[1:-1]
            if intermediates:
                bottleneck_load = sum(betweenness[v] for v in intermediates) / len(intermediates)
            else:
                bottleneck_load = 0.0
            bottleneck_loads.append(bottleneck_load)
            path_weights.append(1.0 / (1.0 + bottleneck_load))
        except nx.NetworkXNoPath:
            pass

    if not path_weights:
        return {"broadcast_influence": 0.0, "avg_path_length": 0.0, "avg_bottleneck_load": 0.0}

    raw = sum(path_weights) / (n - 1)
    return {
        "broadcast_influence": round(raw, 4),
        "avg_path_length": round(sum(path_lengths) / len(path_lengths), 4),
        "avg_bottleneck_load": round(sum(bottleneck_loads) / len(bottleneck_loads), 4)
    }


def _compute_agent_metrics(G: "nx.DiGraph") -> dict[str, dict[str, Any]]:
    """Compute centrality metrics for every agent in the graph.

    Returns agent_name → {
        in_degree, out_degree, degree_centrality,
        betweenness_centrality, closeness_centrality,
        broadcast_influence, clustering_coefficient, reachable_agents
    }
    """
    nodes = list(G.nodes())
    n = len(nodes)

    # Degree metrics
    in_deg  = dict(G.in_degree())
    out_deg = dict(G.out_degree())

    # Centrality measures (normalised so they're comparable across graphs)
    degree_cent   = nx.degree_centrality(G)
    betweenness   = nx.betweenness_centrality(G, normalized=True)
    closeness     = nx.closeness_centrality(G)

    # broadcast_influence — custom metric measuring how reliably an agent can
    # reach others, penalised by bottleneck dependency along each path.
    # Betweenness is computed once here and reused inside the helper.
    broadcast_influence = {node: _broadcast_influence(G, node, betweenness) for node in nodes}

    # Clustering coefficient (on undirected version for meaningful results)
    clustering = nx.clustering(G.to_undirected())

    # Reachability: how many other agents can this node reach?
    reachable: dict[str, int] = {}
    for node in nodes:
        reachable[node] = len(nx.descendants(G, node))

    agents: dict[str, dict[str, Any]] = {}
    for node in nodes:
        bi = broadcast_influence[node]
        agents[node] = {
            "in_degree":              in_deg[node],
            "out_degree":             out_deg[node],
            "degree_centrality":      round(degree_cent[node], 4),
            "betweenness_centrality": round(betweenness[node], 4),
            "closeness_centrality":   round(closeness[node], 4),
            "broadcast_influence":    bi["broadcast_influence"],
            "avg_path_length":        bi["avg_path_length"],
            "avg_bottleneck_load":    bi["avg_bottleneck_load"],
            "clustering_coefficient": round(clustering[node], 4),
            "reachable_agents":       reachable[node],
        }
    return agents


# -----------------------------------------------------------------
# System-level metrics
# -----------------------------------------------------------------

def _classify_topology(G: "nx.DiGraph") -> str:
    """Heuristic topology classification.

    Returns one of:
        star_out, star_in, chain, tree, complete, ring, dag, cyclic, single, unknown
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

    # Star (outward): one hub broadcasts to all others
    for node in G.nodes():
        if G.out_degree(node) == n - 1 and G.in_degree(node) == 0:
            others_out = all(G.out_degree(o) == 0 for o in G.nodes() if o != node)
            if others_out:
                return "star_out"

    # Star (inward): all agents report to one authority
    for node in G.nodes():
        if G.in_degree(node) == n - 1 and G.out_degree(node) == 0:
            others_in = all(G.in_degree(o) == 0 for o in G.nodes() if o != node)
            if others_in:
                return "star_in"

    # Ring: each node has exactly 1 in-edge and 1 out-edge, forming a cycle
    if (n >= 3 and m == n
        and all(G.in_degree(v) == 1 and G.out_degree(v) == 1 for v in G.nodes())
        and nx.is_strongly_connected(G)):
        return "ring"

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

    # Generic cyclic graph (has cycles but doesn't match ring pattern)
    if not nx.is_directed_acyclic_graph(G):
        return "cyclic"

    return "unknown"


def _safe_diameter(G: "nx.DiGraph") -> int | None:
    """Compute diameter safely, handling disconnected graphs and singletons.

    Returns the maximum diameter across all connected components with ≥2 nodes.
    Returns 0 if all components are singletons, None on error.
    """
    try:
        undirected = G.to_undirected()
        components = list(nx.connected_components(undirected))
        multi_node_components = [c for c in components if len(c) > 1]

        if not multi_node_components:
            return 0  # All isolated nodes

        return max(
            nx.diameter(undirected.subgraph(c))
            for c in multi_node_components
        )
    except nx.NetworkXError:
        return None


def _system_level(G: "nx.DiGraph",
                  agent_metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute system-level topology summary.

    Includes density, diameter, topology class, reciprocity, and the top
    bottleneck / authority / broadcast_influence agents.
    """
    n = G.number_of_nodes()
    m = G.number_of_edges()

    density = nx.density(G)
    diameter = _safe_diameter(G)
    topology = _classify_topology(G)

    # Reciprocity: fraction of edges that are bidirectional
    reciprocity = nx.reciprocity(G) if m > 0 else 0.0

    # Top agents by various metrics (guard against empty dict)
    if agent_metrics:
        bottleneck = max(agent_metrics, key=lambda a: agent_metrics[a]["betweenness_centrality"])
        authority = max(agent_metrics, key=lambda a: agent_metrics[a]["in_degree"])
        top_broadcast = max(agent_metrics, key=lambda a: agent_metrics[a]["broadcast_influence"])
    else:
        bottleneck = authority = top_broadcast = None

    return {
        "node_count":       n,
        "edge_count":       m,
        "density":          round(density, 4),
        "diameter":         diameter,
        "topology_class":   topology,
        "is_dag":           nx.is_directed_acyclic_graph(G),
        "weakly_connected": nx.is_weakly_connected(G),
        "reciprocity":      round(reciprocity, 4),
        "top_bottleneck":   bottleneck,
        "top_authority":    authority,
        "top_broadcast":    top_broadcast,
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
        - agent_metrics : per-agent metrics including:
            - in_degree, out_degree
            - degree_centrality, betweenness_centrality, closeness_centrality
            - broadcast_influence, clustering_coefficient, reachable_agents
        - system : system-level topology summary including:
            - node_count, edge_count, density, diameter
            - topology_class (star_out, star_in, chain, tree, complete,
              ring, dag, cyclic, single, unknown)
            - is_dag, weakly_connected, reciprocity
            - top_bottleneck, top_authority, top_broadcast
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
    """Compute network-influence metrics and attach a session ID.

    Convenience wrapper around ``compute_network_influence`` that extracts
    the ``session_id`` from the sessions list at ``session_index`` and
    attaches it to the result dict.

    Parameters
    ----------
    agent_layer_result : dict
        The full Agent Layer JSON (``AgentLayerResult.to_dict()``).
    session_index : int
        Index into the ``sessions`` list to pull the session ID from.
        Defaults to 0 (first session).

    Returns
    -------
    dict
        Same as ``compute_network_influence`` plus ``session_id`` key
        if the session at ``session_index`` exists.
    """
    result = compute_network_influence(agent_layer_result)
    sessions = agent_layer_result.get("sessions", [])
    if 0 <= session_index < len(sessions):
        result["session_id"] = sessions[session_index].get("session_id")
    return result
