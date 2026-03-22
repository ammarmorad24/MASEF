"""
Unnecessary Path Ratio (UPR) — Agent Layer Metric.

Implements Algorithm 2 / Equation 3 from the GEMMAS paper (arXiv:2507.13190).

UPR measures the proportion of communication paths in a multi-agent system
that do NOT contribute meaningfully to the final answer.  A high UPR
indicates that many paths are unnecessary — agents along those paths did
not produce outputs aligned with the system's final answer.

Algorithm overview
------------------
1. Build a directed graph G from the **spatial** adjacency list (the
   static communication topology, not the runtime traversal).
2. Enumerate **all subpaths** P_all:
   - Single-node paths [v] for every node v  (length-1 subpaths).
   - All simple paths between every ordered pair (src, tgt) where src ≠ tgt.
3. For each path p ∈ P_all compute a contribution score:
       C(p) = (# agents on p whose output matches the ground-truth α) / |p|
4. Partition P_all into:
   - P_necessary   = { p ∈ P_all | C(p) ≥ threshold }
   - P_unnecessary  = P_all \\ P_necessary
5. UPR = 1 − |P_necessary| / |P_all|     (Equation 3)

ExtractAnswer
-------------
For each agent v, ``ExtractAnswer(output(v))`` is the agent's ``output_text``
taken from its invocation record.  The correct answer α (ground truth) is the
session's ``final_output`` — the system-level final answer.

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


DEFAULT_THRESHOLD = 0.5


# ------------------------------------------------------------------
# Graph construction
# ------------------------------------------------------------------

def build_spatial_graph(adjacency_list: dict[str, list[str]]) -> "nx.DiGraph":
    """Build a directed graph from the spatial adjacency list."""
    if nx is None:
        raise ImportError("networkx is required for UPR computation. pip install networkx")

    graph = nx.DiGraph()
    for source, targets in adjacency_list.items():
        graph.add_node(source)
        for target in targets:
            graph.add_edge(source, target)
    return graph


# ------------------------------------------------------------------
# Subpath enumeration  (Paper: P_all includes length-1 paths)
# ------------------------------------------------------------------

def enumerate_all_subpaths(graph: "nx.DiGraph") -> list[list[str]]:
    """Enumerate all simple subpaths in *graph*, including single-node paths.

    Returns a list of paths where each path is a list of agent names.
    Single-node paths ``[v]`` are included for every node v so that
    isolated agents and leaf agents are still evaluated.
    """
    all_paths: list[list[str]] = []
    nodes = list(graph.nodes())

    # Length-1: every node is a subpath by itself
    for node in nodes:
        all_paths.append([node])

    # Length ≥ 2: all simple paths between every ordered pair
    for source in nodes:
        for target in nodes:
            if source != target:
                for path in nx.all_simple_paths(graph, source, target):
                    all_paths.append(list(path))

    return all_paths


# ------------------------------------------------------------------
# Contribution score  (Paper: Equation inside Algorithm 2)
# ------------------------------------------------------------------

def contribution_score(
    path: list[str],
    agent_answers: dict[str, str],
    ground_truth: str,
) -> float:
    """Fraction of agents on *path* whose extracted answer matches *ground_truth*.

    Uses substring containment as the match criterion: an agent's output
    is considered correct if ``ground_truth`` appears in the output text
    (case-insensitive) OR vice-versa.  This is intentionally lenient so
    that partial but correct outputs are not penalised.

    Returns 0.0 for an empty path.
    """
    if not path:
        return 0.0

    def _match(agent_output: str | None, truth: str) -> bool:
        if not agent_output or not truth:
            return False
        a = agent_output.lower()
        t = truth.lower()
        # Check short containment in either direction (handles very
        # long final outputs vs. short per-agent answers and vice-versa).
        shorter, longer = (t, a) if len(t) <= len(a) else (a, t)
        # If the shorter text is at most 200 chars, do containment.
        if len(shorter) <= 200:
            return shorter in longer
        # Both texts are long — fall back to token-overlap heuristic:
        # consider it a match if ≥50 % of shorter's words appear in longer.
        shorter_words = set(shorter.split())
        longer_words = set(longer.split())
        if not shorter_words:
            return False
        overlap = len(shorter_words & longer_words) / len(shorter_words)
        return overlap >= 0.5

    correct = sum(1 for agent in path if _match(agent_answers.get(agent), ground_truth))
    return correct / len(path)


# ------------------------------------------------------------------
# Core UPR computation  (Paper: Algorithm 2 / Equation 3)
# ------------------------------------------------------------------

def compute_upr(
    adjacency_list: dict[str, list[str]],
    agent_answers: dict[str, str],
    ground_truth: str,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Compute the Unnecessary Path Ratio (Equation 3).

    Parameters
    ----------
    adjacency_list : dict
        Spatial communication topology  (agent → [target_agents]).
    agent_answers : dict
        agent_name → extracted output text  (ExtractAnswer(output(v))).
    ground_truth : str
        The correct answer α  (typically ``session.final_output``).
    threshold : float
        Contribution score cutoff for classifying a path as necessary.

    Returns
    -------
    dict with keys:
        ``upr_score``        – the UPR value in [0, 1]
        ``total_paths``      – |P_all|
        ``necessary_paths``  – |P_necessary|
        ``unnecessary_paths``– |P_unnecessary|
        ``threshold``        – the threshold used
        ``path_details``     – list of per-path dicts with
                               ``path``, ``score``, ``is_necessary``
    """
    graph = build_spatial_graph(adjacency_list)
    all_paths = enumerate_all_subpaths(graph)

    path_details: list[dict[str, Any]] = []
    necessary_count = 0

    for path in all_paths:
        score = contribution_score(path, agent_answers, ground_truth)
        is_necessary = score >= threshold
        if is_necessary:
            necessary_count += 1
        path_details.append({
            "path": path,
            "score": round(score, 4),
            "is_necessary": is_necessary,
        })

    total = len(all_paths)
    upr = 1.0 - (necessary_count / total) if total > 0 else 0.0

    return {
        "upr_score": round(upr, 4),
        "total_paths": total,
        "necessary_paths": necessary_count,
        "unnecessary_paths": total - necessary_count,
        "threshold": threshold,
        "path_details": path_details,
    }


# ------------------------------------------------------------------
# Agent-output extraction  (Paper: ExtractAnswer(output(v)))
# ------------------------------------------------------------------

def _extract_agent_outputs(session: dict) -> dict[str, str]:
    """Build agent_name → output_text map from invocation records.

    If an agent appears in multiple invocations, the *last* output_text
    is used (in case of revisions / loops).
    """
    answers: dict[str, str] = {}
    invocations = session.get("agent_invocations", session.get("invocations", []))
    for inv in invocations:
        name = inv.get("agent_name")
        output = inv.get("output_text")
        if name and output:
            answers[name] = output  # last-write wins
    return answers


# ------------------------------------------------------------------
# Session-level entry point
# ------------------------------------------------------------------

def compute_session_upr(
    agent_layer_result: dict,
    session_index: int = 0,
    threshold: float = DEFAULT_THRESHOLD,
    *,
    agent_answers: dict[str, Any] | None = None,
    ground_truth: Any | None = None,
) -> dict[str, Any]:
    """Compute UPR for one session.

    In *trace mode* (default) the function extracts agent answers from
    ``output_text`` and derives ground truth from ``final_output``.

    In *benchmark mode* (both ``agent_answers`` and ``ground_truth``
    supplied by the caller) those values are used directly.

    The spatial ``adjacency_list`` from ``agent_layer_result`` is always
    used — never the runtime traversal edges.

    Parameters
    ----------
    agent_layer_result : dict
        Full agent-layer JSON (from parser or traces file).
    session_index : int
        Which session to evaluate.
    threshold : float
        Contribution-score cutoff (default 0.5).
    agent_answers : dict, optional
        Override agent answers (benchmark mode).
    ground_truth : str, optional
        Override ground truth (benchmark mode).

    Returns
    -------
    dict  — ``compute_upr`` output enriched with session metadata.
    """
    sessions = agent_layer_result.get("sessions", [])
    if not (0 <= session_index < len(sessions)):
        return {"error": f"session_index {session_index} out of range"}

    session = sessions[session_index]
    benchmark_mode = agent_answers is not None and ground_truth is not None

    # Always use spatial adjacency (the static topology)
    adj = agent_layer_result.get("adjacency_list", {})

    if not benchmark_mode:
        agent_answers = _extract_agent_outputs(session)
        ground_truth = session.get("final_output", "")

    result = compute_upr(adj, agent_answers, ground_truth, threshold)
    result["session_id"] = session.get("session_id")
    result["input_query"] = session.get("input_query")
    result["mode"] = "benchmark" if benchmark_mode else "trace"
    result["ground_truth_preview"] = (
        ground_truth[:200] + "…" if isinstance(ground_truth, str) and len(ground_truth) > 200
        else ground_truth
    )
    result["agent_answers_preview"] = {
        k: (v[:120] + "…" if isinstance(v, str) and len(v) > 120 else v)
        for k, v in (agent_answers or {}).items()
    }
    return result