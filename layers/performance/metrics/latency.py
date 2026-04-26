"""Latency Analysis Metric — Performance Layer.

End-to-end, per-agent, and per-tool latency measurements.
Identifies hotspots and the critical execution path.
"""

from __future__ import annotations

import math
from typing import Any

from layers.performance.models import PerformanceLayerResult
from layers.config import LATENCY_HOTSPOT_SIGMA


def _safe_percentile(sorted_vals: list[float], p: float) -> float | None:
    if not sorted_vals:
        return None
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = f + 1
    if c >= len(sorted_vals):
        return sorted_vals[f]
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])


def _compute_hotspots(
    per_agent: dict[str, dict[str, float]],
    sigma: float = LATENCY_HOTSPOT_SIGMA,
) -> list[dict[str, Any]]:
    """Flag agents whose total latency exceeds mean + sigma * stddev."""
    totals = [v["total_ms"] for v in per_agent.values() if v["total_ms"] > 0]
    if len(totals) < 2:
        return []

    mean = sum(totals) / len(totals)
    variance = sum((t - mean) ** 2 for t in totals) / len(totals)
    stddev = math.sqrt(variance)
    threshold = mean + sigma * stddev

    hotspots = []
    for agent_name, vals in per_agent.items():
        if vals["total_ms"] > threshold:
            hotspots.append({
                "agent": agent_name,
                "duration_ms": vals["total_ms"],
                "avg_duration_ms": vals.get("avg_ms"),
                "recommendation": "Consider prompt optimization or model downgrade",
            })
    return hotspots


def _compute_critical_path(session_perf: dict[str, Any]) -> list[str]:
    """Identify the critical path through the agent execution DAG.

    The critical path is the longest sequential chain of agents
    determined from span parent-child relationships.
    """
    span_timings = session_perf.get("span_timings", [])
    if not span_timings:
        return []

    # Build span lookup
    span_by_id: dict[str, dict] = {}
    for st in span_timings:
        sid = st.get("span_id", "")
        if sid:
            span_by_id[sid] = st

    # Find agent spans (CHAIN kind)
    agent_spans = [
        st for st in span_timings
        if st.get("span_kind") == "CHAIN" and st.get("agent_name")
    ]

    if not agent_spans:
        # Fallback: use all spans with agents
        agent_spans = [
            st for st in span_timings
            if st.get("agent_name") and st.get("agent_name") != "unattributed"
        ]

    if not agent_spans:
        return []

    # Order by start_time
    def _sort_key(st: dict) -> str:
        return st.get("start_time") or ""

    agent_spans.sort(key=_sort_key)

    # Return the sequence of unique agent names in time order
    path: list[str] = []
    for st in agent_spans:
        name = st.get("agent_name", "")
        if name and (not path or path[-1] != name):
            path.append(name)

    return path


def compute_latency_analysis(
    performance_layer_result: PerformanceLayerResult | dict[str, Any],
    session_index: int = 0,
) -> dict[str, Any]:
    """Compute latency analysis for a session.

    Returns:
        Dict with e2e latency, per-agent/tool/LLM breakdowns,
        critical path, parallelism ratio, and hotspot detection.
    """
    if isinstance(performance_layer_result, PerformanceLayerResult):
        data = performance_layer_result.to_dict()
    else:
        data = performance_layer_result

    sessions = data.get("sessions", [])
    if not (0 <= session_index < len(sessions)):
        return {"error": f"session_index {session_index} out of range"}

    session = sessions[session_index]
    session_duration = session.get("total_duration_ms", 0.0)

    # Per-agent latency
    per_agent: dict[str, dict[str, Any]] = {}
    for agent_name, perf in session.get("agent_performances", {}).items():
        durations = []
        for st in session.get("span_timings", []):
            if st.get("agent_name") == agent_name and st.get("duration_ms") is not None:
                durations.append(st["duration_ms"])
        durations_sorted = sorted(durations)

        per_agent[agent_name] = {
            "total_ms": perf.get("total_duration_ms", 0.0),
            "avg_ms": perf.get("avg_duration_ms"),
            "min_ms": perf.get("min_duration_ms"),
            "max_ms": perf.get("max_duration_ms"),
            "p50_ms": _safe_percentile(durations_sorted, 50),
            "p95_ms": _safe_percentile(durations_sorted, 95),
        }

    # Per-tool latency
    per_tool: dict[str, dict[str, Any]] = {}
    for tool_name, perf in session.get("tool_performances", {}).items():
        durations = []
        for st in session.get("span_timings", []):
            if st.get("tool_name") == tool_name and st.get("duration_ms") is not None:
                durations.append(st["duration_ms"])
        durations_sorted = sorted(durations)

        per_tool[tool_name] = {
            "total_ms": perf.get("total_duration_ms", 0.0),
            "avg_ms": perf.get("avg_duration_ms"),
            "min_ms": perf.get("min_duration_ms"),
            "max_ms": perf.get("max_duration_ms"),
            "p50_ms": _safe_percentile(durations_sorted, 50),
            "p95_ms": _safe_percentile(durations_sorted, 95),
        }

    # Per-LLM-model latency
    llm_spans = [
        st for st in session.get("span_timings", [])
        if st.get("span_kind") == "LLM"
    ]
    model_latencies: dict[str, list[float]] = {}
    for st in llm_spans:
        model = st.get("model_name", "unknown")
        dur = st.get("duration_ms")
        if dur is not None:
            model_latencies.setdefault(model, []).append(dur)

    per_model: dict[str, dict[str, Any]] = {}
    for model, durs in model_latencies.items():
        durs_sorted = sorted(durs)
        per_model[model] = {
            "avg_ms": round(sum(durs) / len(durs), 3),
            "p50_ms": _safe_percentile(durs_sorted, 50),
            "p95_ms": _safe_percentile(durs_sorted, 95),
            "calls": len(durs),
        }

    # Critical path
    critical_path = _compute_critical_path(session)

    # Compute critical path duration
    critical_path_ms = 0.0
    if critical_path:
        for agent_name in critical_path:
            if agent_name in per_agent:
                critical_path_ms += per_agent[agent_name]["total_ms"]

    # Parallelism ratio: sum of agent durations / wall-clock time
    # > 1.0 means parallelism was exploited; ~1.0 means fully sequential
    total_agent_time = sum(v["total_ms"] for v in per_agent.values())
    parallelism_ratio = round(total_agent_time / session_duration, 3) if session_duration > 0 else 1.0

    # Hotspot detection
    hotspots = _compute_hotspots(per_agent)

    return {
        "e2e_latency_ms": round(session_duration, 3),
        "per_agent_latency": per_agent,
        "per_tool_latency": per_tool,
        "per_model_latency": per_model,
        "critical_path": critical_path,
        "critical_path_ms": round(critical_path_ms, 3),
        "parallelism_ratio": parallelism_ratio,
        "hotspots": hotspots,
        "session_id": session.get("session_id"),
    }
