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
  - expected_traversed   : declared edges that WERE used at runtime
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


def _runtime_edges(session: dict) -> set[tuple[str, str]]:
    """Return the set of (source, target) pairs that actually fired."""
    edges: set[tuple[str, str]] = set()
    for hf in session.get("handoffs", []):
        edges.add((hf["source_agent"], hf["target_agent"]))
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

    Returns dicts of expected_traversed, skipped_required,
    skipped_conditional, and unexpected_edges.
    """
    expected_traversed:  list[dict[str, Any]] = []
    skipped_required:    list[dict[str, Any]] = []
    skipped_conditional: list[dict[str, Any]] = []

    declared_pairs: set[tuple[str, str]] = set()

    for edge in declared:
        pair = (edge["source"], edge["target"])
        declared_pairs.add(pair)
        etype = edge.get("edge_type", "unknown")
        traversed = pair in runtime

        if traversed:
            expected_traversed.append({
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
    for src, tgt in runtime:
        if (src, tgt) not in declared_pairs:
            unexpected.append({"source": src, "target": tgt})

    return {
        "expected_traversed":  expected_traversed,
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

    adherence = traversed_declared / max(required_declared, 1)

    - 1.0 = every required edge was traversed, no unexpected edges
    - Penalties for skipped required edges and unexpected edges
    """
    traversed = len(classification["expected_traversed"])
    skipped_req = len(classification["skipped_required"])
    unexpected  = len(classification["unexpected_edges"])

    # Denominator: required edges = total - conditional skipped
    # (conditional edges that weren't traversed are OK)
    required = traversed + skipped_req
    if required == 0:
        return 1.0  # no required edges, nothing to violate

    # Base score from required edge coverage
    base = traversed / required

    # Penalty for unexpected edges (each one reduces score)
    if unexpected > 0:
        penalty = unexpected / max(total_declared, 1)
        base = max(0.0, base - penalty * 0.5)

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
        - expected_traversed     : list of edges declared AND traversed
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
    runtime  = _runtime_edges(session)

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
        "adherence_score":       score,
        "is_fully_conformant":   is_conformant,
        "total_declared_edges":  len(declared),
        "total_required_edges":  total_required,
        "total_runtime_edges":   len(runtime),
        "expected_traversed":    classification["expected_traversed"],
        "skipped_required":      classification["skipped_required"],
        "skipped_required_count": len(classification["skipped_required"]),
        "skipped_conditional":   classification["skipped_conditional"],
        "unexpected_edges":      classification["unexpected_edges"],
        "unexpected_count":      len(classification["unexpected_edges"]),
        "session_id":            session.get("session_id"),
    }
