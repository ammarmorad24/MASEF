"""Throughput Metric — Performance Layer.

Requests per second, tokens per second, concurrent execution capacity.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from layers.performance.models import PerformanceLayerResult


def _parse_iso_time(ts: str | None) -> datetime | None:
    if not ts:
        return None
    for fmt in (
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
    ):
        try:
            return datetime.strptime(ts, fmt)
        except ValueError:
            continue
    return None


def _compute_concurrent_spans(span_timings: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute maximum and average concurrent agent spans via time-overlap analysis."""
    # Only consider spans with timing data
    timed = [
        st for st in span_timings
        if st.get("start_time") and st.get("end_time") and st.get("agent_name")
    ]
    if not timed:
        return {"max_concurrent_agents": 1, "avg_concurrent_agents": 1.0, "parallel_execution_ratio": 0.0}

    # Parse times
    events: list[tuple[float, str]] = []  # (timestamp, 'start'|'end')
    for st in timed:
        start = _parse_iso_time(st["start_time"])
        end = _parse_iso_time(st["end_time"])
        if start and end:
            events.append((start.timestamp(), "start"))
            events.append((end.timestamp(), "end"))

    if not events:
        return {"max_concurrent_agents": 1, "avg_concurrent_agents": 1.0, "parallel_execution_ratio": 0.0}

    events.sort(key=lambda e: (e[0], 0 if e[1] == "end" else 1))

    max_concurrent = 0
    current = 0
    concurrent_samples: list[int] = []

    for ts, event_type in events:
        if event_type == "start":
            current += 1
            max_concurrent = max(max_concurrent, current)
            concurrent_samples.append(current)
        else:
            concurrent_samples.append(current)
            current = max(0, current - 1)

    avg_concurrent = round(sum(concurrent_samples) / len(concurrent_samples), 2) if concurrent_samples else 1.0

    total_agents = len(set(st.get("agent_name") for st in timed if st.get("agent_name")))
    parallel_ratio = round((avg_concurrent - 1) / max(total_agents - 1, 1), 3) if total_agents > 1 else 0.0

    return {
        "max_concurrent_agents": max_concurrent,
        "avg_concurrent_agents": avg_concurrent,
        "parallel_execution_ratio": parallel_ratio,
    }


def compute_throughput(
    performance_layer_result: PerformanceLayerResult | dict[str, Any],
    session_index: int = 0,
) -> dict[str, Any]:
    """Compute throughput metrics for a session.

    Returns:
        Dict with request throughput, token throughput,
        per-agent/tool throughput, and concurrent capacity.
    """
    if isinstance(performance_layer_result, PerformanceLayerResult):
        data = performance_layer_result.to_dict()
    else:
        data = performance_layer_result

    sessions = data.get("sessions", [])
    if not (0 <= session_index < len(sessions)):
        return {"error": f"session_index {session_index} out of range"}

    session = sessions[session_index]
    session_duration_ms = session.get("total_duration_ms", 0.0)
    session_duration_s = session_duration_ms / 1000.0 if session_duration_ms else 0.0

    span_timings = session.get("span_timings", [])
    total_spans = len(span_timings)

    # Total requests (all spans)
    total_requests = total_spans
    rps = round(total_requests / session_duration_s, 3) if session_duration_s > 0 else 0.0

    # Token throughput
    total_prompt = session.get("total_tokens_prompt", 0) or 0
    total_completion = session.get("total_tokens_completion", 0) or 0
    total_tokens = total_prompt + total_completion
    tps = round(total_tokens / session_duration_s, 3) if session_duration_s > 0 else 0.0

    # Per-agent throughput
    agent_throughput: dict[str, dict[str, Any]] = {}
    for agent_name, perf in session.get("agent_performances", {}).items():
        agent_tokens = (perf.get("total_tokens_total") or 0)
        agent_dur_s = (perf.get("total_duration_ms") or 0) / 1000.0
        invocations = perf.get("invocations", 0) + perf.get("llm_calls", 0)
        agent_throughput[agent_name] = {
            "invocations": invocations,
            "tokens_per_second": round(agent_tokens / agent_dur_s, 3) if agent_dur_s > 0 else 0.0,
        }

    # Per-tool throughput
    tool_throughput: dict[str, dict[str, Any]] = {}
    for tool_name, perf in session.get("tool_performances", {}).items():
        tool_dur_ms = perf.get("avg_duration_ms") or 0
        tool_throughput[tool_name] = {
            "invocations": perf.get("invocations", 0),
            "avg_response_time_ms": round(tool_dur_ms, 3),
        }

    # Concurrent capacity
    concurrent = _compute_concurrent_spans(span_timings)

    return {
        "total_requests": total_requests,
        "total_duration_s": round(session_duration_s, 3),
        "requests_per_second": rps,
        "tokens_per_second": tps,
        "agent_throughput": agent_throughput,
        "tool_throughput": tool_throughput,
        "concurrent_capacity": concurrent,
        "session_id": session.get("session_id"),
    }
