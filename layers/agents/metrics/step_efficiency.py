"""
Step Efficiency — Agent Layer Metric

the gap between the *optimal* number of agent steps and the *actual*
number taken is a lightweight, trace-only proxy for execution regret.

    efficiency = optimal_steps / actual_steps   (in [0, 1])

Optimal steps = length of the shortest path from entry_point to the
terminal agent that was actually reached (using BFS on the declared graph).
Actual steps  = the number of distinct agent activations observed.

Also reports:
  - step_overhead   : actual - optimal  (extra steps taken)
  - repeated_agents : agents invoked more than once
  - optimal_path    : the BFS shortest path (what *should* have happened)
"""

from __future__ import annotations

from collections import deque
from typing import Any


# -----------------------------------------------------------------
# BFS shortest path on declared adjacency
# -----------------------------------------------------------------

def _bfs_shortest_path(
    adjacency_list: dict[str, list[str]],
    source: str,
    target: str,
) -> list[str] | None:
    """Return the shortest path from source to target, or None."""
    if source == target:
        return [source]

    visited: set[str] = {source}
    queue: deque[list[str]] = deque([[source]])

    while queue:
        path = queue.popleft()
        node = path[-1]
        for neighbour in adjacency_list.get(node, []):
            if neighbour == target:
                return path + [neighbour]
            if neighbour not in visited:
                visited.add(neighbour)
                queue.append(path + [neighbour])
    return None


# -----------------------------------------------------------------
# Actual step extraction
# -----------------------------------------------------------------

def _extract_actual_sequence(session: dict) -> list[str]:
    """Extract the ordered sequence of distinct agent activations.

    Consecutive invocations of the SAME agent are collapsed (multi-step
    ReAct work ≠ an extra step).
    """
    sequence: list[str] = []

    invocations = session.get("agent_invocations", [])
    if invocations:
        for inv in invocations:
            agent = inv["agent_name"]
            if not sequence or sequence[-1] != agent:
                sequence.append(agent)
        return sequence

    # Fallback: reconstruct from handoffs
    handoffs = session.get("handoffs", [])
    if handoffs:
        for hf in handoffs:
            src = hf["source_agent"]
            tgt = hf["target_agent"]
            if not sequence or sequence[-1] != src:
                sequence.append(src)
            if not sequence or sequence[-1] != tgt:
                sequence.append(tgt)
        return sequence

    return session.get("active_agents", [])


def _count_repeats(sequence: list[str]) -> dict[str, int]:
    """Return agents that appear more than once (name → count)."""
    counts: dict[str, int] = {}
    for agent in sequence:
        counts[agent] = counts.get(agent, 0) + 1
    return {a: c for a, c in counts.items() if c > 1}


# -----------------------------------------------------------------
# Main entry point
# -----------------------------------------------------------------

def compute_session_step_efficiency(
    agent_layer_result: dict,
    session_index: int = 0,
) -> dict[str, Any]:
    """Measure step efficiency for a session.

    Parameters
    ----------
    agent_layer_result : dict
        The full Agent Layer JSON.
    session_index : int
        Which session to evaluate.

    Returns
    -------
    dict with:
        - efficiency_score  : float in [0, 1]  (1.0 = optimal)
        - is_optimal        : bool
        - optimal_steps     : int (shortest path length)
        - actual_steps      : int (observed distinct agent activations)
        - step_overhead     : int (actual - optimal)
        - optimal_path      : list[str]
        - actual_sequence   : list[str]
        - repeated_agents   : dict[str, int]
        - session_id        : str
    """
    sessions = agent_layer_result.get("sessions", [])
    if not (0 <= session_index < len(sessions)):
        return {"error": f"session_index {session_index} out of range"}

    session = sessions[session_index]
    adj     = agent_layer_result.get("adjacency_list", {})
    entry   = agent_layer_result.get("entry_point")

    # Actual execution
    actual_seq = _extract_actual_sequence(session)
    actual_steps = len(actual_seq)

    # Determine the terminal agent reached in this session
    terminal_reached = actual_seq[-1] if actual_seq else None

    # Determine the destination from route_taken if available
    route = session.get("route_taken")
    destination = route or terminal_reached

    # Optimal path via BFS
    optimal_path: list[str] = []
    if entry and destination and adj:
        path = _bfs_shortest_path(adj, entry, destination)
        if path:
            optimal_path = path

    optimal_steps = len(optimal_path) if optimal_path else actual_steps

    # Efficiency
    if actual_steps == 0:
        efficiency = 1.0
    else:
        efficiency = min(optimal_steps / actual_steps, 1.0)

    overhead = max(actual_steps - optimal_steps, 0)
    is_optimal = (overhead == 0)

    return {
        "efficiency_score":  round(efficiency, 4),
        "is_optimal":        is_optimal,
        "optimal_steps":     optimal_steps,
        "actual_steps":      actual_steps,
        "step_overhead":     overhead,
        "optimal_path":      optimal_path,
        "actual_sequence":   actual_seq,
        "repeated_agents":   _count_repeats(actual_seq),
        "session_id":        session.get("session_id"),
    }
