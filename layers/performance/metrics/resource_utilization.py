"""Resource Utilization Metric — Performance Layer.

CPU, memory, and GPU usage per agent.

Two modes:
  - trace_based (default): Derives approximate utilization from trace data.
  - runtime_monitoring: Uses psutil samples captured during execution.
"""

from __future__ import annotations

from typing import Any

from layers.performance.models import PerformanceLayerResult


def _classify_intensity(token_total: int) -> str:
    """Classify an agent's token intensity level."""
    if token_total >= 5000:
        return "high"
    if token_total >= 1000:
        return "medium"
    return "low"


def compute_resource_utilization(
    performance_layer_result: PerformanceLayerResult | dict[str, Any],
    session_index: int = 0,
) -> dict[str, Any]:
    """Compute resource utilization metrics for a session.

    In trace-based mode, uses token throughput and span footprint
    as proxies for compute and memory utilization respectively.

    If runtime_monitoring data is available (psutil samples captured
    during run_example.py execution), actual CPU/memory/GPU metrics
    are included.

    Returns:
        Dict with cpu, memory, per_agent breakdown, and runtime_monitoring.
    """
    if isinstance(performance_layer_result, PerformanceLayerResult):
        data = performance_layer_result.to_dict()
    else:
        data = performance_layer_result

    sessions = data.get("sessions", [])
    if not (0 <= session_index < len(sessions)):
        return {"error": f"session_index {session_index} out of range"}

    session = sessions[session_index]
    session_duration_ms = session.get("total_duration_ms", 0.0) or 0.0
    session_duration_s = session_duration_ms / 1000.0

    total_prompt = session.get("total_tokens_prompt", 0) or 0
    total_completion = session.get("total_tokens_completion", 0) or 0
    total_tokens = total_prompt + total_completion
    span_timings = session.get("span_timings", [])
    total_spans = len(span_timings)

    # Peak tokens per second across the session
    # Approximate by computing per-agent tokens/second
    agent_peak_tps = 0.0
    per_agent: dict[str, dict[str, Any]] = {}
    for agent_name, perf in session.get("agent_performances", {}).items():
        agent_tokens = (perf.get("total_tokens_total") or 0)
        agent_dur_s = (perf.get("total_duration_ms") or 0) / 1000.0
        llm_calls = perf.get("llm_calls", 0)
        avg_per_call = round(agent_tokens / llm_calls, 1) if llm_calls > 0 else 0

        tps = agent_tokens / agent_dur_s if agent_dur_s > 0 else 0.0
        agent_peak_tps = max(agent_peak_tps, tps)

        per_agent[agent_name] = {
            "token_intensity": _classify_intensity(agent_tokens),
            "llm_calls": llm_calls,
            "tokens_total": agent_tokens,
            "tokens_prompt": perf.get("total_tokens_prompt", 0) or 0,
            "tokens_completion": perf.get("total_tokens_completion", 0) or 0,
            "tokens_reasoning": perf.get("total_tokens_reasoning", 0) or 0,
            "avg_tokens_per_call": avg_per_call,
        }

    avg_tps = round(total_tokens / session_duration_s, 3) if session_duration_s > 0 else 0.0
    peak_tps = round(agent_peak_tps, 3)

    # Memory proxy: estimate from span footprint
    # Average span size ~2KB based on empirical measurement
    AVG_SPAN_SIZE_BYTES = 2048
    estimated_peak_mb = round((total_spans * AVG_SPAN_SIZE_BYTES) / (1024 * 1024), 2)

    mode = "trace_based"
    runtime_data = data.get("runtime_monitoring")

    result: dict[str, Any] = {
        "mode": mode,
        "cpu": {
            "measurement": "token_throughput_proxy",
            "avg_tokens_per_second": avg_tps,
            "peak_tokens_per_second": peak_tps,
        },
        "memory": {
            "measurement": "span_footprint_proxy",
            "total_spans": total_spans,
            "avg_span_size_bytes": AVG_SPAN_SIZE_BYTES,
            "estimated_peak_memory_mb": estimated_peak_mb,
        },
        "per_agent": per_agent,
        "runtime_monitoring": None,
    }

    # If runtime monitoring data is available, enrich the result
    if runtime_data:
        result["mode"] = "runtime_monitoring"
        result["runtime_monitoring"] = runtime_data

        # Override CPU with actual measurements
        cpu_samples = runtime_data.get("cpu_samples", [])
        mem_samples = runtime_data.get("memory_samples_mb", [])
        if cpu_samples:
            result["cpu"] = {
                "measurement": "psutil",
                "avg_cpu_percent": round(sum(cpu_samples) / len(cpu_samples), 2),
                "peak_cpu_percent": round(max(cpu_samples), 2),
                "sample_count": len(cpu_samples),
            }
        if mem_samples:
            result["memory"] = {
                "measurement": "psutil",
                "avg_memory_mb": round(sum(mem_samples) / len(mem_samples), 2),
                "peak_memory_mb": round(max(mem_samples), 2),
                "sample_count": len(mem_samples),
            }

        # GPU data if available
        gpu_samples = runtime_data.get("gpu_samples")
        if gpu_samples:
            result["gpu"] = {
                "measurement": "nvidia_smi_or_pynvml",
                "avg_gpu_utilization_percent": round(
                    sum(s.get("gpu_utilization", 0) for s in gpu_samples) / len(gpu_samples), 2
                ),
                "peak_gpu_utilization_percent": round(
                    max(s.get("gpu_utilization", 0) for s in gpu_samples), 2
                ),
                "avg_memory_mb": round(
                    sum(s.get("memory_used_mb", 0) for s in gpu_samples) / len(gpu_samples), 2
                ),
                "peak_memory_mb": round(
                    max(s.get("memory_used_mb", 0) for s in gpu_samples), 2
                ),
                "sample_count": len(gpu_samples),
            }

    result["session_id"] = session.get("session_id")
    return result
