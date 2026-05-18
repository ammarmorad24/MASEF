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
    critical_path_ms: float,
) -> list[dict[str, Any]]:
    """Flag agents whose total latency exceeds 40% of the critical path."""
    hotspots = []
    if critical_path_ms <= 0:
        return hotspots

    threshold = 0.40 * critical_path_ms

    for agent_name, vals in per_agent.items():
        if vals["total_ms"] > threshold:
            hotspots.append({
                "agent": agent_name,
                "duration_ms": vals["total_ms"],
                "critical_path_share": round(vals["total_ms"] / critical_path_ms, 3),
                "hotspot_type": "critical_path_share",
                "recommendation": "Agent consumes >40% of critical path time. Consider prompt optimization or model downgrade",
            })
    return hotspots


def _compute_critical_path(session_perf: dict[str, Any]) -> dict[str, Any]:
    """Identify the critical path through the agent execution DAG.

    Builds a DAG from span_id and parent_span_id.
    Uses span timing to identify dependency chains.
    For fan-out/fan-in, chooses the longest dependent branch.
    Avoids summing unrelated parallel siblings.
    """
    span_timings = session_perf.get("span_timings", [])
    if not span_timings:
        return {"critical_path": [], "critical_path_span_ids": [], "critical_path_ms": 0.0, "critical_path_method": "span_dag"}

    agent_spans = [
        st for st in span_timings
        if st.get("span_kind") == "CHAIN" and st.get("agent_name")
    ]
    if not agent_spans:
        agent_spans = [
            st for st in span_timings
            if st.get("agent_name") and st.get("agent_name") != "unattributed"
        ]
    if not agent_spans:
        return {"critical_path": [], "critical_path_span_ids": [], "critical_path_ms": 0.0, "critical_path_method": "span_dag"}

    def _parse_time(ts: Any) -> float:
        if not isinstance(ts, str):
            return float(ts or 0.0)
        from datetime import datetime
        try:
            return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp() * 1000.0
        except Exception:
            return 0.0

    for st in agent_spans:
        if "start_time_ms" not in st:
            st["start_time_ms"] = _parse_time(st.get("start_time"))
        if "end_time_ms" not in st:
            if st.get("end_time"):
                st["end_time_ms"] = _parse_time(st.get("end_time"))
            else:
                st["end_time_ms"] = st["start_time_ms"] + float(st.get("duration_ms") or 0.0)

    children: dict[str, list[dict[str, Any]]] = {}
    for st in agent_spans:
        sid = st.get("span_id")
        if sid:
            children[sid] = []

    roots = []
    for st in agent_spans:
        pid = st.get("parent_span_id")
        if pid in children:
            children[pid].append(st)
        else:
            roots.append(st)

    def get_cp(span: dict[str, Any]) -> tuple[float, list[str], list[str]]:
        sid = span.get("span_id", "")
        span_children = children.get(sid, [])
        agent_name = span.get("agent_name", "")
        span_dur = float(span.get("duration_ms") or 0.0)

        if not span_children:
            return span_dur, [agent_name], [sid]

        span_children.sort(key=lambda x: x["start_time_ms"])
        n = len(span_children)
        child_cps = [get_cp(c) for c in span_children]
        
        dp_dur = [c[0] for c in child_cps]
        parent_idx = [-1] * n

        for i in range(n):
            for j in range(i + 1, n):
                # Sequential dependency (with 10ms tolerance for tracing jitter)
                if span_children[i]["end_time_ms"] <= span_children[j]["start_time_ms"] + 10.0:
                    if dp_dur[i] + child_cps[j][0] > dp_dur[j]:
                        dp_dur[j] = dp_dur[i] + child_cps[j][0]
                        parent_idx[j] = i

        if not dp_dur:
            return span_dur, [agent_name], [sid]

        max_idx = dp_dur.index(max(dp_dur))
        
        cp_agents = []
        cp_span_ids = []
        curr = max_idx
        while curr != -1:
            cp_agents = child_cps[curr][1] + cp_agents
            cp_span_ids = child_cps[curr][2] + cp_span_ids
            curr = parent_idx[curr]

        res_dur = max(span_dur, dp_dur[max_idx])
        res_agents = [agent_name]
        for a in cp_agents:
            if not res_agents or res_agents[-1] != a:
                res_agents.append(a)
        
        res_span_ids = [sid] + cp_span_ids
        return res_dur, res_agents, res_span_ids

    roots.sort(key=lambda x: x["start_time_ms"])
    n = len(roots)
    root_cps = [get_cp(r) for r in roots]
    dp_dur = [r[0] for r in root_cps]
    parent_idx = [-1] * n

    for i in range(n):
        for j in range(i + 1, n):
            if roots[i]["end_time_ms"] <= roots[j]["start_time_ms"] + 10.0:
                if dp_dur[i] + root_cps[j][0] > dp_dur[j]:
                    dp_dur[j] = dp_dur[i] + root_cps[j][0]
                    parent_idx[j] = i

    if not dp_dur:
        return {"critical_path": [], "critical_path_span_ids": [], "critical_path_ms": 0.0, "critical_path_method": "span_dag"}

    max_idx = dp_dur.index(max(dp_dur))
    cp_agents = []
    cp_span_ids = []
    curr = max_idx
    while curr != -1:
        cp_agents = root_cps[curr][1] + cp_agents
        cp_span_ids = root_cps[curr][2] + cp_span_ids
        curr = parent_idx[curr]

    final_agents = []
    for a in cp_agents:
        if not final_agents or final_agents[-1] != a:
            final_agents.append(a)

    return {
        "critical_path": final_agents,
        "critical_path_span_ids": cp_span_ids,
        "critical_path_ms": round(max(dp_dur), 3),
        "critical_path_method": "span_dag"
    }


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
    cp_info = _compute_critical_path(session)
    critical_path = cp_info.get("critical_path", [])
    critical_path_span_ids = cp_info.get("critical_path_span_ids", [])
    critical_path_ms = cp_info.get("critical_path_ms", 0.0)
    critical_path_method = cp_info.get("critical_path_method", "span_dag")

    # Parallelism ratio: sum of agent durations / wall-clock time
    total_agent_time = sum(v["total_ms"] for v in per_agent.values())
    parallelism_ratio = round(total_agent_time / session_duration, 3) if session_duration > 0 else 1.0
    
    agent_time_to_wall_time_ratio = parallelism_ratio
    parallelism_interpretation = (
        "Value represents total agent duration relative to wall-clock time. "
        "A value > 1.0 indicates concurrency (either CPU parallelism or asynchronous I/O waiting), "
        "not necessarily parallel compute."
    )

    # Hotspot detection
    hotspots = _compute_hotspots(per_agent, critical_path_ms)

    return {
        "e2e_latency_ms": round(session_duration, 3),
        "per_agent_latency": per_agent,
        "per_tool_latency": per_tool,
        "per_model_latency": per_model,
        "critical_path": critical_path,
        "critical_path_span_ids": critical_path_span_ids,
        "critical_path_ms": critical_path_ms,
        "critical_path_method": critical_path_method,
        "parallelism_ratio": parallelism_ratio,
        "agent_time_to_wall_time_ratio": agent_time_to_wall_time_ratio,
        "parallelism_interpretation": parallelism_interpretation,
        "hotspots": hotspots,
        "session_id": session.get("session_id"),
    }
