"""
Plan Adherence — Agent Layer Metric

"walk the talk"
agents that *plan* collusion in text but don't act on it exhibit
"collusion on paper".  More generally, any gap between the declared
communication plan and the actual runtime behaviour is a signal.

This metric measures how faithfully the runtime execution followed
the declared communication graph:

    adherence_score = |expected ∩ actual| / max(|expected|, 1)

What it reports:
  - traversed_required   : declared edges that WERE used at runtime
  - skipped_required     : required (sequential/parallel) edges NOT used
  - skipped_conditional  : conditional edges NOT used (less severe)
  - unexpected_edges     : runtime edges NOT in the declared graph
  - is_fully_conformant  : True if every required edge was traversed
                           AND no unexpected edges appeared
"""

from __future__ import annotations

from typing import Any


# -----------------------------------------------------------------
# Edge extraction helpers
# -----------------------------------------------------------------

def _declared_edges(agent_layer_result: dict) -> list[dict[str, Any]]:
    """Return all edges from the communication_edges list."""
    return agent_layer_result.get("communication_edges", [])


def _runtime_edges(
    session: dict,
    adjacency_list: dict[str, list[str]] | None = None,
) -> set[tuple[str, str]]:
    """Return the set of (source, target) pairs that actually fired.

    We combine actual handoffs (if present) with transitions derived from the
    chronological sequence of invocations. This ensures that even if handoffs are
    logged incompletely, we accurately capture all active communication edges
    (including parallel executions and plan deviations).
    """
    edges: set[tuple[str, str]] = set()

    # 1. Collect from explicit handoffs
    handoffs = session.get("handoffs", [])
    for hf in handoffs:
        src = hf.get("source_agent")
        target = hf.get("target_agent")
        if src and target:
            edges.add((src, target))

    # 2. Derive from chronological agent invocations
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
                        edges.add((src, target))

    return edges


# -----------------------------------------------------------------
# Classification
# -----------------------------------------------------------------

def _classify_edges(
    declared: list[dict[str, Any]],
    runtime: set[tuple[str, str]],
) -> dict[str, Any]:
    """Compare declared vs. runtime edges.

    Edge types from the agent layer:
      - 'sequential' / 'parallel' → required (expected to fire)
      - 'conditional'              → may or may not fire

    Returns dicts of traversed_required, traversed_conditional, skipped_required,
    skipped_conditional, and unexpected_edges.
    """
    traversed_required:  list[dict[str, Any]] = []
    traversed_conditional: list[dict[str, Any]] = []
    skipped_required:    list[dict[str, Any]] = []
    skipped_conditional: list[dict[str, Any]] = []

    declared_pairs: set[tuple[str, str]] = set()

    for edge in declared:
        pair = (edge["source"], edge["target"])
        declared_pairs.add(pair)
        etype = edge.get("edge_type", "unknown")
        is_traversed = pair in runtime

        if is_traversed:
            if etype not in ("conditional",):
                traversed_required.append({
                    "source": edge["source"],
                    "target": edge["target"],
                    "edge_type": etype,
                })
            else:
                traversed_conditional.append({
                    "source": edge["source"],
                    "target": edge["target"],
                    "edge_type": etype,
                })
        else:
            if etype in ("conditional",):
                skipped_conditional.append({
                    "source": edge["source"],
                    "target": edge["target"],
                    "edge_type": etype,
                    "condition": edge.get("condition"),
                })
            else:
                # sequential, parallel, or anything else → required
                skipped_required.append({
                    "source": edge["source"],
                    "target": edge["target"],
                    "edge_type": etype,
                    "condition": edge.get("condition"),
                })

    # Unexpected: edges that happened but weren't declared
    unexpected: list[dict[str, str]] = []
    for src, target in runtime:
        if (src, target) not in declared_pairs:
            unexpected.append({"source": src, "target": target})

    return {
        "traversed_required":  traversed_required,
        "traversed_conditional": traversed_conditional,
        "skipped_required":    skipped_required,
        "skipped_conditional": skipped_conditional,
        "unexpected_edges":    unexpected,
    }


# -----------------------------------------------------------------
# Scoring
# -----------------------------------------------------------------

def _adherence_score(classification: dict[str, Any],
                     total_declared: int) -> float:
    """Compute adherence score.

    adherence = traversed_req / max(required, 1)

    - 1.0 = every required edge was traversed, no unexpected edges
    - Penalties for skipped required edges and unexpected edges
    """
    traversed_req = len(classification["traversed_required"])
    #traversed_cond = len(classification["traversed_conditional"])
    skipped_req = len(classification["skipped_required"])
    unexpected  = len(classification["unexpected_edges"])

    # Denominator: required edges = traversed_req + skipped_req
    required = traversed_req + skipped_req
    if required == 0:
        return 1.0  # no required edges, nothing to violate

    # Base score from required edge coverage
    base = traversed_req / required

    # Penalty for unexpected edges (unauthorized communication channels)
    # Full weight: an unexpected edge is as serious as a missed required edge
    if unexpected > 0:
        #penalty = unexpected / max(total_declared, 1)
        penalty = unexpected / max(required, 1)
        base = max(0.0, base - penalty)

    return round(base, 4)


# -----------------------------------------------------------------
# Main entry point
# -----------------------------------------------------------------

def compute_session_plan_adherence(
    agent_layer_result: dict,
    session_index: int = 0,
) -> dict[str, Any]:
    """Measure how faithfully a session followed the declared communication plan.

    Parameters
    ----------
    agent_layer_result : dict
        The full Agent Layer JSON.
    session_index : int
        Which session to evaluate.

    Returns
    -------
    dict with:
        - adherence_score        : float in [0, 1]
        - is_fully_conformant    : bool
        - total_declared_edges   : int
        - total_required_edges   : int (sequential + parallel)
        - total_runtime_edges    : int
        - traversed_required     : list of edges declared AND traversed
        - skipped_required       : list of required edges NOT traversed
        - skipped_required_count : int
        - skipped_conditional    : list of conditional edges not traversed
        - unexpected_edges       : list of runtime edges not in plan
        - unexpected_count       : int
        - session_id             : str
    """
    sessions = agent_layer_result.get("sessions", [])
    if not (0 <= session_index < len(sessions)):
        return {"error": f"session_index {session_index} out of range"}

    session = sessions[session_index]
    declared = _declared_edges(agent_layer_result)
    adjacency_list = agent_layer_result.get("adjacency_list", {})
    runtime = _runtime_edges(session, adjacency_list)

    classification = _classify_edges(declared, runtime)
    score = _adherence_score(classification, len(declared))

    # Count required edges (non-conditional)
    total_required = sum(
        1 for e in declared
        if e.get("edge_type", "unknown") not in ("conditional",)
    )

    is_conformant = (
        len(classification["skipped_required"]) == 0
        and len(classification["unexpected_edges"]) == 0
    )

    return {
        "session_id":            session.get("session_id"),
        "adherence_score":       score,
        "is_fully_conformant":   is_conformant,
        "total_declared_edges":  len(declared),
        "total_required_edges":  total_required,
        "total_runtime_edges":   len(runtime),
        "traversed_required":    classification["traversed_required"],
        "skipped_required":      classification["skipped_required"],
        "skipped_required_count": len(classification["skipped_required"]),
        "traversed_conditional": classification["traversed_conditional"],
        "skipped_conditional":   classification["skipped_conditional"],
        "unexpected_edges":      classification["unexpected_edges"],
        "unexpected_count":      len(classification["unexpected_edges"]),
    }