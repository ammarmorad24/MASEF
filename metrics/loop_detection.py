"""
Loop Detection — Agent Layer Metric (Structural Reporter)

Reports cyclic handoff patterns in multi-agent execution.
Does NOT judge whether a cycle is good or bad — that requires
cross-layer analysis (content progression, quality improvement).

What it reports:
  - Cycles: any time control returns to a previously active agent
  - Iteration count: how many times each cycle repeats
  - Cycle pattern: the agent sequence that repeats (e.g. [writer, critic])
  - Terminated: whether the system broke out of the cycle

Important distinctions:
  - Same agent invoked consecutively (billing → billing → billing):
    NOT a cycle. Normal multi-step work (ReAct pattern).
  - A → B → A: ONE cycle occurrence (A→B pattern repeated)
  - A → B → A → B → A: TWO cycle occurrences (same pattern stuck)
  - A → B → A → C: NOT a stuck loop — correction/re-routing
    (returned to A but then went somewhere NEW)

Parallel execution (fan-out / fan-in):
  - A → [B, C] → D  is NOT a loop. B and C run in parallel.
  - The metric distinguishes parallel branches from sequential handoffs.

  The Agent Layer reports the structure; other layers judge the value.

Works entirely from Agent Layer output — no external data needed.
"""

from __future__ import annotations

from typing import Any


# -----------------------------------------------------------------
# Execution flow extraction  (parallelism-aware)
# -----------------------------------------------------------------

def _build_handoff_graph(session: dict) -> dict[str, list[str]]:
    """Build a directed adjacency from the session's actual handoffs.

    Returns source_agent → [target_agents] for edges that actually fired.
    """
    adj: dict[str, list[str]] = {}
    handoffs = session.get("handoffs", [])
    for hf in handoffs:
        src = hf["source_agent"]
        tgt = hf["target_agent"]
        adj.setdefault(src, [])
        if tgt not in adj[src]:
            adj[src].append(tgt)
    return adj


def _detect_parallel_groups(session: dict) -> dict[str, list[str]]:
    """Detect fan-out groups: agents that share the same source.

    Returns  source → [parallel children].
    Only includes entries where there are 2+ children (actual parallelism).
    """
    adj = _build_handoff_graph(session)
    return {src: targets for src, targets in adj.items() if len(targets) >= 2}


def _detect_fan_in(session: dict) -> dict[str, list[str]]:
    """Detect fan-in points: agents that receive handoffs from 2+ sources.

    Returns  target → [sources].
    """
    incoming: dict[str, list[str]] = {}
    for hf in session.get("handoffs", []):
        tgt = hf["target_agent"]
        src = hf["source_agent"]
        incoming.setdefault(tgt, [])
        if src not in incoming[tgt]:
            incoming[tgt].append(src)
    return {tgt: srcs for tgt, srcs in incoming.items() if len(srcs) >= 2}


def _extract_handoff_sequence(session: dict) -> list[str]:
    """Extract the ordered sequence of distinct agent activations.

    Consecutive invocations of the SAME agent are collapsed into one
    (that's normal multi-step work, not a loop).

    Falls back to reconstructing the sequence from handoffs if
    agent_invocations is empty.
    """
    sequence: list[str] = []

    invocations = session.get("agent_invocations", [])
    if invocations:
        for inv in invocations:
            agent = inv["agent_name"]
            if not sequence or sequence[-1] != agent:
                sequence.append(agent)
        return sequence

    # Fallback: reconstruct from handoffs list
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

    # Last resort: just the active_agents in order (no handoff info)
    return session.get("active_agents", [])


def _build_execution_flow(session: dict) -> list[Any]:
    """Build a parallelism-aware execution flow.

    Returns a list where each element is either:
      - a string (single agent, sequential step)
      - a list of strings (parallel agents running concurrently)

    Example: ["orchestrator", ["researcher_1", "researcher_2"], "writer", "critic", "db_saver"]
    """
    handoff_adj = _build_handoff_graph(session)
    fan_in = _detect_fan_in(session)

    # Find the starting agent (appears in handoffs as source but not target,
    # or the first invocation)
    all_sources = set()
    all_targets = set()
    for hf in session.get("handoffs", []):
        all_sources.add(hf["source_agent"])
        all_targets.add(hf["target_agent"])

    starts = all_sources - all_targets
    if not starts:
        # fallback to first invocation
        invocations = session.get("agent_invocations", [])
        if invocations:
            starts = {invocations[0]["agent_name"]}
        elif session.get("active_agents"):
            starts = {session["active_agents"][0]}
        else:
            return []

    start = sorted(starts)[0]  # deterministic

    flow: list[Any] = []
    visited: set[str] = set()
    queue = [start]

    while queue:
        current = queue.pop(0)
        if current in visited:
            continue
        visited.add(current)

        targets = handoff_adj.get(current, [])

        if len(targets) >= 2:
            # Fan-out: this agent spawns parallel branches
            flow.append(current)
            # Add the parallel group
            parallel = [t for t in targets if t not in visited]
            if parallel:
                flow.append(parallel)
                for t in parallel:
                    visited.add(t)
                # Find the fan-in point (common target of parallel agents)
                # and continue from there
                for t in parallel:
                    for next_t in handoff_adj.get(t, []):
                        if next_t not in visited:
                            queue.append(next_t)
        elif len(targets) == 1:
            flow.append(current)
            if targets[0] not in visited:
                queue.append(targets[0])
        else:
            # Terminal agent
            flow.append(current)

    return flow


def _format_execution_flow(flow: list[Any]) -> str:
    """Format the execution flow as a human-readable string.

    Sequential steps separated by ' → ', parallel groups shown as '(A ∥ B)'.
    """
    parts = []
    for item in flow:
        if isinstance(item, list):
            parts.append("(" + " ∥ ".join(item) + ")")
        else:
            parts.append(item)
    return " → ".join(parts)


# -----------------------------------------------------------------
# Cycle detection
# -----------------------------------------------------------------

def _find_cycles(sequence: list[str]) -> list[dict[str, Any]]:
    """Find repeating handoff patterns in the sequence.

    Looks for subsequences that repeat consecutively.
    A cycle of length L starting at index i means:
        sequence[i : i+L] == sequence[i+L : i+2L]

    Also counts how many times the pattern repeats consecutively.

    Returns a list of cycle dicts, each with:
      - pattern: the repeating agent sequence 
      - start_index: where the first occurrence starts
      - repetitions: how many times it repeats (2 = appeared twice)
      - total_agents_involved: how many sequence slots are consumed
    """
    cycles: list[dict[str, Any]] = []
    n = len(sequence)
    visited: set[int] = set()  # indices already part of a detected cycle

    # Try pattern lengths from 1 up to half the sequence
    for pattern_len in range(1, n // 2 + 1):
        i = 0
        while i <= n - 2 * pattern_len:
            if i in visited:
                i += 1
                continue

            pattern = sequence[i : i + pattern_len]
            reps = 1

            # Count consecutive repetitions
            j = i + pattern_len
            while j + pattern_len <= n and sequence[j : j + pattern_len] == pattern:
                reps += 1
                j += pattern_len

            if reps >= 2:
                # Mark these indices as visited so we don't double-count
                for idx in range(i, i + pattern_len * reps):
                    visited.add(idx)

                cycles.append({
                    "pattern": pattern,
                    "start_index": i,
                    "repetitions": reps,
                    "total_agents_involved": pattern_len * reps,
                })
                i = j  # skip past this cycle
            else:
                i += 1

    return cycles


def _find_structural_cycles(adj: dict[str, list[str]]) -> list[dict[str, Any]]:
    """Find all simple cycles in the adjacency list using DFS.

    Returns a list of dicts, each with:
      - cycle: the agent sequence forming the cycle (first == last)
      - length: number of edges in the cycle
    """
    cycles: list[dict[str, Any]] = []
    seen_cycles: set[tuple[str, ...]] = set()

    nodes = list(adj.keys())

    for start in nodes:
        # DFS from start, looking for paths that return to start
        stack: list[tuple[str, list[str]]] = [(start, [start])]
        while stack:
            node, path = stack.pop()
            for neighbor in adj.get(node, []):
                if neighbor == start and len(path) > 1:
                    cycle_path = path + [neighbor]
                    # Normalize: rotate so smallest agent is first
                    agents_in_cycle = cycle_path[:-1]
                    min_idx = agents_in_cycle.index(min(agents_in_cycle))
                    normalized = tuple(agents_in_cycle[min_idx:] + agents_in_cycle[:min_idx])
                    if normalized not in seen_cycles:
                        seen_cycles.add(normalized)
                        cycles.append({
                            "cycle": cycle_path,
                            "length": len(cycle_path) - 1,
                        })
                elif neighbor not in path:
                    stack.append((neighbor, path + [neighbor]))

    return cycles


# -----------------------------------------------------------------
# Main entry point
# -----------------------------------------------------------------

def compute_session_loop_detection(
    agent_layer_result: dict,
    session_index: int = 0,
) -> dict[str, Any]:
    """Report cyclic handoff patterns in a session.

    Parameters
    ----------
    agent_layer_result : dict
        The full Agent Layer JSON.
    session_index : int
        Which session to evaluate.

    Returns
    -------
    dict with:
        - has_cycles: bool
        - cycle_count: int (runtime repeated patterns)
        - cycles: list of runtime cycle details
        - structural_cycles: list of cycles in the adjacency graph
        - execution_flow: parallelism-aware execution order
        - execution_flow_str: human-readable flow string
        - parallel_groups: fan-out groups detected
        - fan_in_points: fan-in points detected
        - handoff_sequence: the collapsed agent sequence (flat)
        - total_handoffs: number of transitions between agents
        - session_id: str
    """
    sessions = agent_layer_result.get("sessions", [])
    if not (0 <= session_index < len(sessions)):
        return {"error": f"session_index {session_index} out of range"}

    session = sessions[session_index]

    # ── Flat sequence & runtime cycle detection ─────────────────────
    sequence = _extract_handoff_sequence(session)
    cycles = _find_cycles(sequence)
    total_handoffs = max(len(sequence) - 1, 0)

    # ── Parallelism-aware execution flow ────────────────────────────
    execution_flow = _build_execution_flow(session)
    execution_flow_str = _format_execution_flow(execution_flow)
    parallel_groups = _detect_parallel_groups(session)
    fan_in_points = _detect_fan_in(session)

    # ── Structural cycle detection from adjacency list ──────────────
    adj = agent_layer_result.get("adjacency_list", {})
    structural_cycles = _find_structural_cycles(adj)

    # Check which structural cycles were actually traversed at runtime
    traversed_edges = set()
    for edge in agent_layer_result.get("communication_edges", []):
        if edge.get("traversed", False):
            traversed_edges.add((edge["source"], edge["target"]))

    for sc in structural_cycles:
        cycle_edges = list(zip(sc["cycle"], sc["cycle"][1:]))
        sc["traversed"] = all(e in traversed_edges for e in cycle_edges)

    has_runtime_cycles = len(cycles) > 0
    has_structural_cycles = len(structural_cycles) > 0

    return {
        "has_cycles": has_runtime_cycles or has_structural_cycles,
        "cycle_count": len(cycles),
        "cycles": cycles,
        "structural_cycles": structural_cycles,
        "structural_cycle_count": len(structural_cycles),
        "execution_flow": execution_flow,
        "execution_flow_str": execution_flow_str,
        "parallel_groups": parallel_groups,
        "fan_in_points": fan_in_points,
        "handoff_sequence": sequence,
        "total_handoffs": total_handoffs,
        "session_id": session.get("session_id"),
    }
