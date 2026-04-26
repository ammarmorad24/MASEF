"""Scalability Analysis Metric — Performance Layer.

Performance under increasing load/agents by comparing
across multiple evaluation runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from layers.performance.models import PerformanceLayerResult


def _load_previous_runs(output_dir: str | Path, current_run_id: str) -> list[dict[str, Any]]:
    """Load performance layer traces from previous runs in the output directory."""
    root = Path(output_dir)
    if not root.is_dir():
        return []

    runs: list[dict[str, Any]] = []

    for run_dir in sorted(root.iterdir()):
        if not run_dir.is_dir():
            continue
        perf_trace = run_dir / "performance_layer_traces.json"
        if not perf_trace.exists():
            continue
        try:
            data = json.loads(perf_trace.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue

        # Skip the current run
        if run_dir.name == current_run_id:
            continue

        # Extract summary stats
        sessions = data.get("sessions", [])
        if not sessions:
            continue

        session = sessions[0]  # Use first session as representative
        run_id = run_dir.name

        # Count agents
        agent_count = len(session.get("agent_performances", {}))
        tool_count = len(session.get("tool_performances", {}))
        total_tokens = session.get("total_tokens_total", 0) or 0
        duration_ms = session.get("total_duration_ms", 0) or 0

        # Load cost data if available
        cost_file = run_dir / "performance_cost_analysis.json"
        cost_usd = 0.0
        if cost_file.exists():
            try:
                cost_data = json.loads(cost_file.read_text(encoding="utf-8"))
                cost_usd = cost_data.get("estimated_cost_usd", {}).get("total", 0.0)
            except (json.JSONDecodeError, OSError):
                pass

        runs.append({
            "run_id": run_id,
            "agent_count": agent_count,
            "tool_count": tool_count,
            "duration_ms": duration_ms,
            "total_tokens": total_tokens,
            "cost_usd": cost_usd,
        })

    return runs


def _simple_linear_regression(x: list[float], y: list[float]) -> tuple[float, float]:
    """Compute slope and intercept for simple linear regression."""
    n = len(x)
    if n < 2:
        return 0.0, 0.0
    sum_x = sum(x)
    sum_y = sum(y)
    sum_xy = sum(xi * yi for xi, yi in zip(x, y))
    sum_x2 = sum(xi ** 2 for xi in x)

    denom = n * sum_x2 - sum_x ** 2
    if denom == 0:
        return 0.0, sum_y / n

    slope = (n * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / n
    return slope, intercept


def _classify_scaling(slope: float) -> str:
    """Classify the scaling behavior based on regression slope."""
    if slope < 0.8:
        return "sublinear"
    if slope <= 1.2:
        return "linear"
    return "superlinear"


def compute_scalability_analysis(
    performance_layer_result: PerformanceLayerResult | dict[str, Any],
    *,
    output_dir: str | Path | None = None,
    current_run_id: str | None = None,
    session_index: int = 0,
) -> dict[str, Any]:
    """Compute scalability analysis by comparing current run with previous runs.

    Compares performance metrics across runs with different numbers
    of agents to assess scaling characteristics.

    Returns:
        Dict with scaling metrics (agents vs duration/tokens/cost),
        bottleneck agent identification, and recommendations.
    """
    if isinstance(performance_layer_result, PerformanceLayerResult):
        data = performance_layer_result.to_dict()
    else:
        data = performance_layer_result

    sessions = data.get("sessions", [])
    if not (0 <= session_index < len(sessions)):
        return {"error": f"session_index {session_index} out of range"}

    session = sessions[session_index]
    current_agents = len(session.get("agent_performances", {}))
    current_duration = session.get("total_duration_ms", 0.0) or 0.0
    current_tokens = session.get("total_tokens_total", 0) or 0

    # Load previous runs
    previous_runs: list[dict[str, Any]] = []
    if output_dir and current_run_id:
        previous_runs = _load_previous_runs(output_dir, current_run_id)

    # Build data points (current + previous)
    all_runs = [
        {
            "run_id": current_run_id or "current",
            "agent_count": current_agents,
            "duration_ms": current_duration,
            "total_tokens": current_tokens,
            "cost_usd": 0.0,  # Will be populated if cost data is available
        }
    ]
    all_runs.extend(previous_runs)

    # Sort by agent count
    all_runs.sort(key=lambda r: r["agent_count"])

    # Scaling analysis: agents vs duration
    agents_vals = [r["agent_count"] for r in all_runs]
    duration_vals = [r["duration_ms"] for r in all_runs]
    tokens_vals = [r["total_tokens"] for r in all_runs]
    cost_vals = [r["cost_usd"] for r in all_runs]

    scaling_metrics: dict[str, Any] = {}

    if len(set(agents_vals)) >= 2:
        # Agents vs Duration
        slope, _ = _simple_linear_regression(
            [float(a) for a in agents_vals],
            [float(d) for d in duration_vals],
        )
        scaling_metrics["agents_vs_duration"] = {
            "data_points": [
                {"agents": r["agent_count"], "duration_ms": r["duration_ms"]}
                for r in all_runs
            ],
            "scaling_coefficient": round(slope, 4),
            "scaling_type": _classify_scaling(slope),
        }

        # Agents vs Tokens
        slope_t, _ = _simple_linear_regression(
            [float(a) for a in agents_vals],
            [float(t) for t in tokens_vals],
        )
        scaling_metrics["agents_vs_tokens"] = {
            "data_points": [
                {"agents": r["agent_count"], "total_tokens": r["total_tokens"]}
                for r in all_runs
            ],
            "scaling_coefficient": round(slope_t, 4),
            "scaling_type": _classify_scaling(slope_t),
        }

        # Agents vs Cost (only if we have cost data)
        if any(r["cost_usd"] > 0 for r in all_runs):
            slope_c, _ = _simple_linear_regression(
                [float(a) for a in agents_vals],
                [float(c) for c in cost_vals],
            )
            scaling_metrics["agents_vs_cost"] = {
                "data_points": [
                    {"agents": r["agent_count"], "cost_usd": r["cost_usd"]}
                    for r in all_runs
                ],
                "scaling_coefficient": round(slope_c, 4),
                "scaling_type": _classify_scaling(slope_c),
            }
    else:
        # Not enough data points for regression
        scaling_metrics["note"] = (
            f"Only {len(all_runs)} run(s) available with {len(set(agents_vals))} "
            "distinct agent count(s). Run more examples with different agent "
            "counts to enable scaling analysis."
        )

    # Bottleneck identification
    bottleneck_agent = None
    bottleneck_cause = None
    agent_perfs = session.get("agent_performances", {})
    if agent_perfs:
        # Agent with highest average duration
        max_avg = 0.0
        for name, perf in agent_perfs.items():
            avg = perf.get("avg_duration_ms") or 0
            if avg > max_avg:
                max_avg = avg
                bottleneck_agent = name
                bottleneck_cause = "highest_avg_latency"

        # Also check token intensity
        max_tokens = 0
        token_heavy = None
        for name, perf in agent_perfs.items():
            t = perf.get("total_tokens_total") or 0
            if t > max_tokens:
                max_tokens = t
                token_heavy = name

        # If token-heavy agent is different from latency-heavy, mention both
        if token_heavy and token_heavy != bottleneck_agent:
            bottleneck_cause = f"highest_avg_latency ({bottleneck_agent}), highest_tokens ({token_heavy})"

    # Recommendations
    recommendations: list[str] = []
    if bottleneck_agent:
        recommendations.append(
            f"Agent '{bottleneck_agent}' is the performance bottleneck — "
            "consider prompt optimization, model downgrade, or caching"
        )
    if len(all_runs) < 3:
        recommendations.append(
            "Run more examples with different agent counts to improve "
            "scalability analysis reliability"
        )

    return {
        "runs_compared": len(all_runs),
        "scaling_metrics": scaling_metrics,
        "bottleneck_agent": bottleneck_agent,
        "bottleneck_cause": bottleneck_cause,
        "recommendations": recommendations,
        "session_id": session.get("session_id"),
    }
