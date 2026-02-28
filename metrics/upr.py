"""
Unnecessary Path Ratio (UPR) — Agent Layer Metric

Measures what fraction of communication paths in the agent graph are useless.

    UPR = 1 - |P_necessary| / |P_all|

A path is *necessary* if the agents on it collectively produce enough
correct reasoning (contribution_score >= threshold).

Two modes:
  Level 1 (benchmark): caller provides agent_answers + ground_truth externally.
  Level 2 (trace-only): everything is derived from the Agent Layer output.
      - ground_truth  = session.route_taken  (the system's own decision)
      - agent_answers = derived from handoffs & active participation
      - adjacency     = session-active edges only (from handoffs)

"""

from __future__ import annotations

from typing import Any, Optional

# networkx is only needed when actually computing UPR
try:
    import networkx as nx
except ImportError:
    nx = None  # type: ignore


DEFAULT_THRESHOLD = 0.5


# -----------------------------------------------------------------
# Graph helpers
# -----------------------------------------------------------------

def build_spatial_graph(adjacency_list: dict[str, list[str]]) -> "nx.DiGraph":
    """Build a directed graph from an adjacency list.

    Parameters
    ----------
    adjacency_list : dict
        Maps agent_name -> list of target agent_names.

    Returns
    -------
    nx.DiGraph
    """
    if nx is None:
        raise ImportError("networkx is required for UPR computation. pip install networkx")

    G = nx.DiGraph()
    for source, targets in adjacency_list.items():
        G.add_node(source)
        for target in targets:
            G.add_edge(source, target)
    return G


def enumerate_all_paths(G: "nx.DiGraph") -> list[list[str]]:
    """Enumerate every simple path between every pair of distinct nodes."""
    all_paths: list[list[str]] = []
    nodes = list(G.nodes())
    for source in nodes:
        for target in nodes:
            if source != target:
                for path in nx.all_simple_paths(G, source, target):
                    all_paths.append(list(path))
    return all_paths


# -----------------------------------------------------------------
# Scoring
# -----------------------------------------------------------------

def contribution_score(
    path: list[str],
    agent_answers: dict[str, Any],
    ground_truth: Any,
) -> float:
    """Score a path by the fraction of agents on it that gave the correct answer.

    Parameters
    ----------
    path : list[str]
        Ordered list of agent names in this path.
    agent_answers : dict
        Maps agent_name -> that agent's answer for this problem.
    ground_truth : Any
        The correct / reference answer.

    Returns
    -------
    float in [0, 1]
    """
    if not path:
        return 0.0
    correct = sum(1 for agent in path if agent_answers.get(agent) == ground_truth)
    return correct / len(path)


def filter_necessary_paths(
    all_paths: list[list[str]],
    agent_answers: dict[str, Any],
    ground_truth: Any,
    threshold: float = DEFAULT_THRESHOLD,
) -> list[list[str]]:
    """Return only paths whose contribution_score >= threshold."""
    return [
        p for p in all_paths
        if contribution_score(p, agent_answers, ground_truth) >= threshold
    ]


# -----------------------------------------------------------------
# Level 1 — benchmark mode (caller provides answers + ground truth)
# -----------------------------------------------------------------

def compute_upr(
    adjacency_list: dict[str, list[str]],
    agent_answers: dict[str, Any],
    ground_truth: Any,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Compute UPR given an explicit adjacency list, answers, and ground truth.

    This is the raw / benchmark version — the caller is responsible for
    providing all three inputs.

    Returns
    -------
    dict with upr, total_paths, necessary_paths, unnecessary_paths,
    all_paths, necessary, unnecessary, threshold.
    """
    G = build_spatial_graph(adjacency_list)
    all_paths = enumerate_all_paths(G)
    necessary = filter_necessary_paths(all_paths, agent_answers, ground_truth, threshold)
    necessary_set = {tuple(p) for p in necessary}
    unnecessary = [p for p in all_paths if tuple(p) not in necessary_set]

    total = len(all_paths)
    upr = 1.0 - (len(necessary) / total) if total > 0 else 0.0

    return {
        "upr": round(upr, 4),
        "total_paths": total,
        "necessary_paths": len(necessary),
        "unnecessary_paths": len(unnecessary),
        "threshold": threshold,
        "all_paths": all_paths,
        "necessary": necessary,
        "unnecessary": unnecessary,
    }


# -----------------------------------------------------------------
# Level 2 — trace-only mode (everything derived from Agent Layer)
# -----------------------------------------------------------------

def _build_session_adjacency(session: dict, agent_layer_result: dict | None = None) -> dict[str, list[str]]:
    """Build an adjacency list from only the **traversed** edges in the session.

    In trace mode we only care about what actually happened — edges that
    were not traversed at runtime are excluded.

    Falls back to the full adjacency list (filtered to traversed edges)
    from agent_layer_result if session-level handoff data is not available.
    """
    adj: dict[str, list[str]] = {}

    # Try session-level handoffs first (handoffs = traversed by definition)
    handoffs = session.get("handoffs", [])
    active_agents = session.get("active_agents", [])

    if handoffs:
        for agent in active_agents:
            adj[agent] = []
        for hf in handoffs:
            src = hf["source_agent"]
            tgt = hf["target_agent"]
            adj.setdefault(src, [])
            if tgt not in adj[src]:
                adj[src].append(tgt)
            adj.setdefault(tgt, [])
        return adj

    # Fallback: use communication_edges from agent_layer_result,
    # but ONLY traversed ones
    if agent_layer_result:
        traversed_edges: list[tuple[str, str]] = []
        for edge in agent_layer_result.get("communication_edges", []):
            if edge.get("traversed", False):
                traversed_edges.append((edge["source"], edge["target"]))

        if traversed_edges:
            participating = set()
            for agent in agent_layer_result.get("agent_profiles", {}).values():
                if isinstance(agent, dict) and agent.get("participated", False):
                    participating.add(agent["agent_name"])

            for src, tgt in traversed_edges:
                adj.setdefault(src, [])
                if tgt not in adj[src]:
                    adj[src].append(tgt)
                adj.setdefault(tgt, [])

            # Ensure all participating agents are in the adjacency
            for agent in participating:
                adj.setdefault(agent, [])

            return adj

        # Last fallback: full adjacency list (no traversal info available)
        full_adj = agent_layer_result.get("adjacency_list", {})
        if full_adj:
            for agent, targets in full_adj.items():
                adj[agent] = list(targets)
            return adj

    return adj


def _derive_agent_answers(session: dict, agent_layer_result: dict | None = None) -> dict[str, str]:
    """Derive each agent's 'answer' from the session data.

    Strategy:
      - For a routing agent (has next_agent): its answer = the agent it
        routed to (e.g. "billing_agent").
      - For a terminal/worker agent: its answer = itself if the session's
        route_taken points to it (it was the chosen destination), else None.

    Falls back to communication graph data when agent_invocations is empty.
    """
    route_taken = session.get("route_taken", "")
    answers: dict[str, str] = {}

    invocations = session.get("agent_invocations", [])
    handoffs = session.get("handoffs", [])

    # Build a handoff map: source -> list of targets
    handoff_targets: dict[str, list[str]] = {}
    for hf in handoffs:
        handoff_targets.setdefault(hf["source_agent"], []).append(hf["target_agent"])

    if invocations:
        for inv in invocations:
            name = inv["agent_name"]
            if name in answers:
                continue  # keep first decision per agent

            next_ag = inv.get("next_agent")
            if next_ag:
                # Router: its answer = who it handed off to
                answers[name] = next_ag
            elif name in handoff_targets:
                # Agent with multiple handoffs (e.g. fan-out orchestrator)
                # Mark as contributing — answer = route_taken (it's on the path)
                answers[name] = route_taken
            else:
                # Terminal agent: "correct" if it IS the chosen destination
                answers[name] = name if name == route_taken else None
        return answers

    # Fallback: derive from handoffs and active_agents
    handoffs = session.get("handoffs", [])
    if handoffs:
        # Agents that handed off to someone → their answer is who they routed to
        for hf in handoffs:
            src = hf["source_agent"]
            tgt = hf["target_agent"]
            if src not in answers:
                answers[src] = tgt

    # Active agents not yet in answers → terminal agents
    for agent in session.get("active_agents", []):
        if agent not in answers:
            answers[agent] = agent if agent == route_taken else None

    # If still empty, derive from agent_layer_result communication graph
    if not answers and agent_layer_result:
        adj = agent_layer_result.get("adjacency_list", {})
        terminal_agents = agent_layer_result.get("terminal_agents", [])
        traversed_edges = set()
        for edge in agent_layer_result.get("communication_edges", []):
            if edge.get("traversed", False):
                traversed_edges.add((edge["source"], edge["target"]))

        for agent, targets in adj.items():
            # Find traversed targets for this agent
            traversed_targets = [t for t in targets if (agent, t) in traversed_edges]
            if traversed_targets:
                answers[agent] = traversed_targets[0]
            elif agent in terminal_agents:
                answers[agent] = agent if agent == route_taken else None
            else:
                # Non-terminal agent with no traversed edges — contributed if in path
                answers[agent] = route_taken if route_taken else None

    return answers


def compute_session_upr(
    agent_layer_result: dict,
    session_index: int = 0,
    threshold: float = DEFAULT_THRESHOLD,
    *,
    agent_answers: dict[str, Any] | None = None,
    ground_truth: Any | None = None,
) -> dict[str, Any]:
    """Compute UPR for a session — works with or without external data.

    Level 2 (default):
        Called with just ``agent_layer_result`` and ``session_index``.
        Derives ground_truth from ``session.route_taken`` and agent_answers
        from the invocation data.  Uses session-active edges only.

    Level 1 (benchmark):
        Pass explicit ``agent_answers`` and ``ground_truth`` to override.
        Uses the full static ``adjacency_list``.

    Parameters
    ----------
    agent_layer_result : dict
        The full Agent Layer JSON (``AgentLayerResult.to_dict()``).
    session_index : int
        Which session to evaluate.
    threshold : float
        Contribution threshold (default 0.5).
    agent_answers : dict, optional
        Override: per-agent answers.  If None, derived from the session.
    ground_truth : optional
        Override: reference answer.  If None, uses ``session.route_taken``.

    Returns
    -------
    dict with upr, total_paths, necessary/unnecessary paths, session context,
    and the mode used ("trace" or "benchmark").
    """
    sessions = agent_layer_result.get("sessions", [])
    if not (0 <= session_index < len(sessions)):
        return {"error": f"session_index {session_index} out of range"}

    session = sessions[session_index]

    # Determine mode
    benchmark_mode = agent_answers is not None and ground_truth is not None

    if benchmark_mode:
        # Level 1: use full static graph + caller data
        adj = agent_layer_result.get("adjacency_list", {})
    else:
        # Level 2: derive everything from the session
        adj = _build_session_adjacency(session, agent_layer_result)
        agent_answers = _derive_agent_answers(session, agent_layer_result)
        ground_truth = session.get("route_taken", "")

        # If no route_taken, try terminal agents from the result
        if not ground_truth:
            terminal_agents = agent_layer_result.get("terminal_agents", [])
            active = session.get("active_agents", [])
            for ta in terminal_agents:
                if ta in active:
                    ground_truth = ta
                    break

    result = compute_upr(adj, agent_answers, ground_truth, threshold)

    # Attach session context
    result["session_id"] = session.get("session_id")
    result["input_query"] = session.get("input_query")
    result["mode"] = "benchmark" if benchmark_mode else "trace"
    result["ground_truth"] = ground_truth
    result["agent_answers"] = agent_answers

    return result
