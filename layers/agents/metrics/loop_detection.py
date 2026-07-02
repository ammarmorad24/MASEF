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


def _build_handoff_graph(session: dict) -> dict[str, list[str]]:
    adj: dict[str, list[str]] = {}

    # 1. Collect from explicit handoffs
    handoffs = session.get("handoffs", [])
    for hf in handoffs:
        src = hf.get("source_agent")
        target = hf.get("target_agent")
        if src and target:
            adj.setdefault(src, [])
            if target not in adj[src]:
                adj[src].append(target)

    # 2. Derive from chronological agent invocations if handoffs are incomplete
    invocations = session.get("invocations", []) or session.get("agent_invocations", [])
    if invocations:
        # If step numbers are present and not uniform (i.e. at least 2 unique non-zero steps),
        # group purely by step to keep parallel executions together.
        # Otherwise, fall back to start_time for chronological sequencing.
        unique_steps = {inv.get("step") for inv in invocations if inv.get("step") is not None and inv.get("step") != 0}
        has_steps = len(unique_steps) > 1
        
        step_agents: dict[Any, set[str]] = {}
        for inv in invocations:
            name = inv.get("agent_name", "")
            if not name:
                continue
            key = inv.get("step") or 0 if has_steps else inv.get("start_time") or ""
            step_agents.setdefault(key, set()).add(name)

        sorted_keys = sorted(step_agents.keys())
        for i in range(len(sorted_keys) - 1):
            curr_key = sorted_keys[i]
            next_key = sorted_keys[i + 1]
            for src in step_agents[curr_key]:
                for target in step_agents[next_key]:
                    if src != target:
                        adj.setdefault(src, [])
                        if target not in adj[src]:
                            adj[src].append(target)

    # Deduplicate targets in each adjacency list while preserving order
    for src in adj:
        seen = set()
        dedup = []
        for t in adj[src]:
            if t not in seen:
                seen.add(t)
                dedup.append(t)
        adj[src] = dedup

    return adj

# { A: [B, C] }  →  A is a parallel dispatcher

def _detect_parallel_groups(session: dict) -> dict[str, list[str]]:
    adj = _build_handoff_graph(session)
    return {src: targets for src, targets in adj.items() if len(targets) >= 2}


# handoffs: [B→D, C→D]  →  { D: [B, C] }  →  D is a fan-in point
def _detect_fan_in(session: dict) -> dict[str, list[str]]:
    incoming: dict[str, list[str]] = {}
    adj = _build_handoff_graph(session)
    for src, targets in adj.items():
        for target in targets:
            incoming.setdefault(target, [])
            if src not in incoming[target]:
                incoming[target].append(src)
    return {target: srcs for target, srcs in incoming.items() if len(srcs) >= 2}

# invocations: [writer, writer, critic, writer]  →  [writer, critic, writer]
def _extract_handoff_sequence(session: dict) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    sequence: list[str] = []
    raw_sequence: list[str] = []
    react_loops: list[dict[str, Any]] = []

    invocations = session.get("agent_invocations") or session.get("invocations", [])
    if invocations:
        current_streak = 0
        for i, inv in enumerate(invocations):
            agent = inv["agent_name"]
            raw_sequence.append(agent)
            if not sequence or sequence[-1] != agent:
                if current_streak > 3:
                    react_loops.append({
                        "agent": raw_sequence[-1 - current_streak],
                        "start_index": i - current_streak,
                        "length": current_streak
                    })
                sequence.append(agent)
                current_streak = 1
            else:
                current_streak += 1
        if current_streak > 3:
            react_loops.append({
                "agent": raw_sequence[-1],
                "start_index": len(raw_sequence) - current_streak,
                "length": current_streak
            })
        return sequence, raw_sequence, react_loops

    handoffs = session.get("handoffs", [])
    if handoffs:
        for hf in handoffs:
            src = hf["source_agent"]
            target = hf["target_agent"]
            if not raw_sequence or raw_sequence[-1] != src:
                raw_sequence.append(src)
            raw_sequence.append(target)
            if not sequence or sequence[-1] != src:
                sequence.append(src)
            if not sequence or sequence[-1] != target:
                sequence.append(target)
        return sequence, raw_sequence, react_loops

    agents = session.get("active_agents", [])
    return agents, agents, []


def _trace_branch(
    node: str,
    adj: dict[str, list[str]],
    visited: set[str],
    fan_in: set[str],
) -> list[str]:
    """Follow a single branch linearly until a fan-in point, dead end, or fork.

    Used to build sub-path lists inside parallel groups so that the full
    structure  A → (B → D ∥ C → E) → F  is preserved rather than flattened.
    """
    branch: list[str] = []
    current: str | None = node
    while current is not None:
        branch.append(current)
        next_nodes = [
            t for t in adj.get(current, [])
            if t not in visited and t not in fan_in
        ]
        if len(next_nodes) == 1:
            visited.add(next_nodes[0])
            current = next_nodes[0]
        else:
            # Dead end, another fork, or converging into a fan-in point
            break
    return branch


def _build_execution_flow(session: dict) -> list[Any]:
    handoff_adj = _build_handoff_graph(session)
    # Pre-compute fan-in points so branch tracing can stop at convergence
    fan_in: set[str] = set(_detect_fan_in(session).keys())

    all_sources = set(handoff_adj.keys())
    all_targets = {tgt for targets in handoff_adj.values() for tgt in targets}

    starts = all_sources - all_targets
    if not starts:
        invocations = session.get("agent_invocations") or session.get("invocations", [])
        if invocations:
            starts = {invocations[0]["agent_name"]}
        elif session.get("active_agents"):
            starts = {session["active_agents"][0]}
        else:
            return []

    start = sorted(starts)[0]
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
            # Fan-out: trace each branch to its sub-path depth
            flow.append(current)
            branches: list[list[str]] = []
            for target in targets:
                if target not in visited:
                    visited.add(target)
                    branch = _trace_branch(target, handoff_adj, visited, fan_in)
                    branches.append(branch)
                else:
                    # Back-edge inside a parallel fan-out
                    flow.append(target)
            if branches:
                flow.append(branches)  # list of lists → parallel sub-paths
                # Resume BFS from successors of each branch tail
                for branch in branches:
                    last = branch[-1]
                    for nxt in handoff_adj.get(last, []):
                        if nxt not in visited:
                            queue.append(nxt)

        elif len(targets) == 1:
            flow.append(current)
            if targets[0] not in visited:
                queue.append(targets[0])
            else:
                # Bug 3 fix: back-edge (cycle closure) — annotate instead of silently drop
                flow.append(targets[0])
        else:
            # Terminal node: no outgoing edges
            flow.append(current)

    # Handle disconnected subgraphs: any node that appeared in handoffs but
    # was never reached by the BFS above gets its own component traced.
    all_handoff_nodes = set(handoff_adj.keys())

    # Build an invocation-order lookup so we pick the right component entry
    # point (e.g. planner before executor in s6) instead of alphabetical order.
    inv_seq = [inv["agent_name"] for inv in (session.get("agent_invocations") or session.get("invocations", []))]
    seen_inv: set[str] = set()
    inv_order: list[str] = []
    for name in inv_seq:
        if name not in seen_inv:
            seen_inv.add(name)
            inv_order.append(name)

    def _pick_component_start(remaining_nodes: list[str]) -> str:
        """Return the remaining node that appears earliest in the invocation
        sequence; fall back to alphabetical order if none match."""
        for name in inv_order:
            if name in remaining_nodes:
                return name
        return remaining_nodes[0]

    remaining = sorted(all_handoff_nodes - visited)
    while remaining:
        component_start = _pick_component_start(remaining)
        flow.append("---")  # component separator
        queue = [component_start]
        while queue:
            current = queue.pop(0)
            if current in visited:
                continue
            visited.add(current)
            targets = handoff_adj.get(current, [])
            if len(targets) >= 2:
                flow.append(current)
                branches = []
                for target in targets:
                    if target not in visited:
                        visited.add(target)
                        branch = _trace_branch(target, handoff_adj, visited, fan_in)
                        branches.append(branch)
                    else:
                        flow.append(target)  # back-edge
                if branches:
                    flow.append(branches)
                    for branch in branches:
                        last = branch[-1]
                        for nxt in handoff_adj.get(last, []):
                            if nxt not in visited:
                                queue.append(nxt)
            elif len(targets) == 1:
                flow.append(current)
                if targets[0] not in visited:
                    queue.append(targets[0])
                else:
                    flow.append(targets[0])  # back-edge (was: `target` — NameError)
            else:
                flow.append(current)
        remaining = sorted(all_handoff_nodes - visited)

    return flow


def _format_execution_flow(flow: list[Any]) -> str:
    parts = []
    for item in flow:
        if isinstance(item, list):
            if item and isinstance(item[0], list):
                # Bug 4 fix: parallel branches with sub-paths → (B → D ∥ C → E)
                branch_strs = [" → ".join(b) for b in item]
                parts.append("(" + " ∥ ".join(branch_strs) + ")")
            else:
                # Simple parallel group → (B ∥ C)
                parts.append("(" + " ∥ ".join(item) + ")")
        else:
            parts.append(item)
    return " → ".join(parts)


def _find_cycles(sequence: list[str]) -> list[dict[str, Any]]:
    cycles: list[dict[str, Any]] = []
    n = len(sequence)
    visited: set[int] = set()

    for pattern_len in range(1, n // 2 + 1):
        i = 0
        while i <= n - 2 * pattern_len:
            if i in visited:
                i += 1
                continue

            pattern = sequence[i : i + pattern_len]
            reps = 1
            j = i + pattern_len
            while j + pattern_len <= n and sequence[j : j + pattern_len] == pattern:
                reps += 1
                j += pattern_len

            if reps >= 2:
                for idx in range(i, i + pattern_len * reps):
                    visited.add(idx)
                cycles.append(
                    {
                        "pattern": pattern,
                        "start_index": i,
                        "repetitions": reps,
                        #"total_agents_involved": pattern_len * reps,
                        "total_agents_involved": len(set(pattern)),
                    }
                )
                i = j
            else:
                i += 1

    return cycles


def _find_structural_cycles(adj: dict[str, list[str]]) -> list[dict[str, Any]]:
    cycles: list[dict[str, Any]] = []
    seen_cycles: set[tuple[str, ...]] = set()

    # Pre-pass: self-loops (A -> A).
    # The main DFS requires len(path) > 1 to close a cycle, which can never
    # be satisfied at the first hop when start == neighbor (path = [start]).
    for node, neighbors in adj.items():
        if node in neighbors:
            cycles.append({"cycle": [node, node], "length": 1})
            seen_cycles.add((node,))  # prevent the DFS from duplicating it

    for start in adj.keys():
        stack: list[tuple[str, list[str]]] = [(start, [start])]
        while stack:
            node, path = stack.pop()
            for neighbor in adj.get(node, []):
                if neighbor == start and len(path) > 1:
                    cycle_path = path + [neighbor]
                    agents_in_cycle = cycle_path[:-1]
                    min_idx = agents_in_cycle.index(min(agents_in_cycle))
                    normalized = tuple(agents_in_cycle[min_idx:] + agents_in_cycle[:min_idx])
                    if normalized not in seen_cycles:
                        seen_cycles.add(normalized)
                        cycles.append({"cycle": cycle_path, "length": len(cycle_path) - 1})
                elif neighbor not in path:
                    stack.append((neighbor, path + [neighbor]))

    return cycles


def compute_session_loop_detection(agent_layer_result: dict, session_index: int = 0) -> dict[str, Any]:
    sessions = agent_layer_result.get("sessions", [])
    if not (0 <= session_index < len(sessions)):
        return {"error": f"session_index {session_index} out of range"}

    session = sessions[session_index]
    sequence, raw_sequence, react_loops = _extract_handoff_sequence(session)
    cycles = _find_cycles(sequence)
    total_handoffs = max(len(sequence) - 1, 0)
    max_react_loop = max((loop["length"] for loop in react_loops), default=0)

    execution_flow = _build_execution_flow(session)
    execution_flow_str = _format_execution_flow(execution_flow)
    parallel_groups = _detect_parallel_groups(session)
    fan_in_points = _detect_fan_in(session)

    adj = agent_layer_result.get("adjacency_list", {})
    structural_cycles = _find_structural_cycles(adj)

    traversed_edges = set()
    for edge in agent_layer_result.get("communication_edges", []):
        if edge.get("traversed", False):
            traversed_edges.add((edge["source"], edge["target"]))

    for cycle in structural_cycles:
        cycle_edges = list(zip(cycle["cycle"], cycle["cycle"][1:]))
        cycle["traversed"] = all(edge in traversed_edges for edge in cycle_edges)

    return {
        "session_id": session.get("session_id"),
        "handoff_sequence": sequence,
        "raw_handoff_sequence": raw_sequence,
        "total_handoffs": total_handoffs,
        "has_runtime_cycles":    len(cycles) > 0,
        "has_structural_cycles": len(structural_cycles) > 0,
        "has_cycles":            len(cycles) > 0 or len(structural_cycles) > 0,
        "cycle_count": len(cycles),
        "cycles": cycles,
        "structural_cycle_count": len(structural_cycles),
        "structural_cycles": structural_cycles,
        "internal_react_loops": react_loops,
        "has_internal_react_loops": len(react_loops) > 0,
        "max_consecutive_invocations": max_react_loop,
        "execution_flow": execution_flow,
        "execution_flow_str": execution_flow_str,
        "parallel_groups": parallel_groups,
        "fan_in_points": fan_in_points,
    }