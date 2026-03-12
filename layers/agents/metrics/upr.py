"""
Unnecessary Path Ratio (UPR) — Agent Layer Metric.
"""

from __future__ import annotations

from typing import Any

try:
    import networkx as nx
except ImportError:
    nx = None  # type: ignore


DEFAULT_THRESHOLD = 0.5


def build_spatial_graph(adjacency_list: dict[str, list[str]]) -> "nx.DiGraph":
    if nx is None:
        raise ImportError("networkx is required for UPR computation. pip install networkx")

    graph = nx.DiGraph()
    for source, targets in adjacency_list.items():
        graph.add_node(source)
        for target in targets:
            graph.add_edge(source, target)
    return graph


def enumerate_all_paths(graph: "nx.DiGraph") -> list[list[str]]:
    all_paths: list[list[str]] = []
    nodes = list(graph.nodes())
    for source in nodes:
        for target in nodes:
            if source != target:
                for path in nx.all_simple_paths(graph, source, target):
                    all_paths.append(list(path))
    return all_paths


def contribution_score(path: list[str], agent_answers: dict[str, Any], ground_truth: Any) -> float:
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
    return [
        path
        for path in all_paths
        if contribution_score(path, agent_answers, ground_truth) >= threshold
    ]


def compute_upr(
    adjacency_list: dict[str, list[str]],
    agent_answers: dict[str, Any],
    ground_truth: Any,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    graph = build_spatial_graph(adjacency_list)
    all_paths = enumerate_all_paths(graph)
    necessary = filter_necessary_paths(all_paths, agent_answers, ground_truth, threshold)
    necessary_set = {tuple(path) for path in necessary}
    unnecessary = [path for path in all_paths if tuple(path) not in necessary_set]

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


def _build_session_adjacency(session: dict, agent_layer_result: dict | None = None) -> dict[str, list[str]]:
    adj: dict[str, list[str]] = {}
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

            for agent in participating:
                adj.setdefault(agent, [])
            return adj

        full_adj = agent_layer_result.get("adjacency_list", {})
        if full_adj:
            for agent, targets in full_adj.items():
                adj[agent] = list(targets)
            return adj

    return adj


def _derive_agent_answers(session: dict, agent_layer_result: dict | None = None) -> dict[str, str]:
    route_taken = session.get("route_taken", "")
    answers: dict[str, str] = {}

    invocations = session.get("agent_invocations", [])
    handoffs = session.get("handoffs", [])
    handoff_targets: dict[str, list[str]] = {}
    for hf in handoffs:
        handoff_targets.setdefault(hf["source_agent"], []).append(hf["target_agent"])

    if invocations:
        for inv in invocations:
            name = inv["agent_name"]
            if name in answers:
                continue
            next_agent = inv.get("next_agent")
            if next_agent:
                answers[name] = next_agent
            elif name in handoff_targets:
                answers[name] = route_taken
            else:
                answers[name] = name if name == route_taken else None
        return answers

    if handoffs:
        for hf in handoffs:
            src = hf["source_agent"]
            tgt = hf["target_agent"]
            if src not in answers:
                answers[src] = tgt

    for agent in session.get("active_agents", []):
        if agent not in answers:
            answers[agent] = agent if agent == route_taken else None

    if not answers and agent_layer_result:
        adj = agent_layer_result.get("adjacency_list", {})
        terminal_agents = agent_layer_result.get("terminal_agents", [])
        traversed_edges = set()
        for edge in agent_layer_result.get("communication_edges", []):
            if edge.get("traversed", False):
                traversed_edges.add((edge["source"], edge["target"]))

        for agent, targets in adj.items():
            traversed_targets = [target for target in targets if (agent, target) in traversed_edges]
            if traversed_targets:
                answers[agent] = traversed_targets[0]
            elif agent in terminal_agents:
                answers[agent] = agent if agent == route_taken else None
            else:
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
    sessions = agent_layer_result.get("sessions", [])
    if not (0 <= session_index < len(sessions)):
        return {"error": f"session_index {session_index} out of range"}

    session = sessions[session_index]
    benchmark_mode = agent_answers is not None and ground_truth is not None

    if benchmark_mode:
        adj = agent_layer_result.get("adjacency_list", {})
    else:
        adj = _build_session_adjacency(session, agent_layer_result)
        agent_answers = _derive_agent_answers(session, agent_layer_result)
        ground_truth = session.get("route_taken", "")
        if not ground_truth:
            terminal_agents = agent_layer_result.get("terminal_agents", [])
            active = session.get("active_agents", [])
            for terminal in terminal_agents:
                if terminal in active:
                    ground_truth = terminal
                    break

    result = compute_upr(adj, agent_answers, ground_truth, threshold)
    result["session_id"] = session.get("session_id")
    result["input_query"] = session.get("input_query")
    result["mode"] = "benchmark" if benchmark_mode else "trace"
    result["ground_truth"] = ground_truth
    result["agent_answers"] = agent_answers
    return result