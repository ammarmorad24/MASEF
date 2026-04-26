"""Cost Analysis Metric — Performance Layer.

Token usage, API costs, cost per task, and reasoning token ratios.
"""

from __future__ import annotations

import json
from typing import Any

from layers.performance.models import PerformanceLayerResult
from layers.performance.pricing import estimate_cost, extract_cost_from_trace, get_pricing


def compute_cost_analysis(
    performance_layer_result: PerformanceLayerResult | dict[str, Any],
    session_index: int = 0,
    *,
    pricing_overrides: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Compute cost analysis for a session.

    Cost estimation strategy:
      1. Extract actual cost from trace metadata (OpenRouter traces).
      2. Fallback: estimate using pricing table per 1K tokens.

    Returns:
        Dict with total/per-model/per-agent token counts and cost,
        cost per task, reasoning token ratio, and cost sources.
    """
    if isinstance(performance_layer_result, PerformanceLayerResult):
        data = performance_layer_result.to_dict()
    else:
        data = performance_layer_result

    sessions = data.get("sessions", [])
    if not (0 <= session_index < len(sessions)):
        return {"error": f"session_index {session_index} out of range"}

    session = sessions[session_index]
    pricing_table = get_pricing()
    if pricing_overrides:
        pricing_table.update(pricing_overrides)

    # ---- Total tokens ----
    total_prompt = session.get("total_tokens_prompt", 0) or 0
    total_completion = session.get("total_tokens_completion", 0) or 0
    total_tokens = session.get("total_tokens_total", 0) or (total_prompt + total_completion)

    # Reasoning tokens (from agent performances)
    total_reasoning = sum(
        perf.get("total_tokens_reasoning", 0) or 0
        for perf in session.get("agent_performances", {}).values()
    )

    reasoning_ratio = round(total_reasoning / total_tokens, 4) if total_tokens > 0 else 0.0

    # ---- Per-model tokens ----
    span_timings = session.get("span_timings", [])
    model_tokens: dict[str, dict[str, int]] = {}
    for st in span_timings:
        if st.get("span_kind") != "LLM":
            continue
        model = st.get("model_name", "unknown")
        if model not in model_tokens:
            model_tokens[model] = {"prompt": 0, "completion": 0, "total": 0}
        prompt = st.get("token_prompt") or 0
        completion = st.get("token_completion") or 0
        model_tokens[model]["prompt"] += prompt
        model_tokens[model]["completion"] += completion
        model_tokens[model]["total"] += (prompt + completion)

    # ---- Per-model cost ----
    per_model_cost: dict[str, float] = {}
    trace_embedded_cost: dict[str, float] = {}
    cost_sources = ["model_pricing_table"]

    # Try to extract actual costs from trace spans
    for st in span_timings:
        if st.get("span_kind") != "LLM":
            continue
        actual_cost = extract_cost_from_trace(st)
        model = st.get("model_name", "unknown")
        if actual_cost is not None:
            trace_embedded_cost.setdefault(model, 0.0)
            trace_embedded_cost[model] += actual_cost

    for model, tokens in model_tokens.items():
        if model in trace_embedded_cost:
            per_model_cost[model] = round(trace_embedded_cost[model], 8)
            if "trace_embedded" not in cost_sources:
                cost_sources.insert(0, "trace_embedded")
        else:
            per_model_cost[model] = estimate_cost(
                model, tokens["prompt"], tokens["completion"], pricing_table
            )

    total_cost = sum(per_model_cost.values())

    # ---- Per-agent tokens & cost ----
    per_agent_tokens: dict[str, dict[str, int]] = {}
    per_agent_cost: dict[str, float] = {}

    for agent_name, perf in session.get("agent_performances", {}).items():
        agent_prompt = perf.get("total_tokens_prompt", 0) or 0
        agent_completion = perf.get("total_tokens_completion", 0) or 0
        agent_total = perf.get("total_tokens_total", 0) or (agent_prompt + agent_completion)

        per_agent_tokens[agent_name] = {
            "prompt": agent_prompt,
            "completion": agent_completion,
            "total": agent_total,
        }

        # Estimate agent cost: attribute LLM spans to agents, sum per-model
        agent_cost = 0.0
        for st in span_timings:
            if st.get("agent_name") != agent_name or st.get("span_kind") != "LLM":
                continue
            model = st.get("model_name", "unknown")
            p = st.get("token_prompt") or 0
            c = st.get("token_completion") or 0
            if model in trace_embedded_cost and total_cost > 0:
                # Proportional allocation of trace-embedded cost
                model_total_tokens = model_tokens.get(model, {}).get("total", 1)
                if model_total_tokens > 0:
                    proportion = (p + c) / model_total_tokens
                    agent_cost += per_model_cost.get(model, 0.0) * proportion
            else:
                agent_cost += estimate_cost(model, p, c, pricing_table)

        per_agent_cost[agent_name] = round(agent_cost, 8)

    # ---- Cost per task ----
    total_tasks = len(sessions)  # Each session = 1 task
    avg_cost_per_task = round(total_cost / total_tasks, 8) if total_tasks > 0 else 0.0

    return {
        "total_tokens": {
            "prompt": total_prompt,
            "completion": total_completion,
            "total": total_tokens,
            "reasoning": total_reasoning,
        },
        "per_model_tokens": model_tokens,
        "per_agent_tokens": per_agent_tokens,
        "estimated_cost_usd": {
            "total": round(total_cost, 8),
            "per_model": per_model_cost,
            "per_agent": per_agent_cost,
        },
        "cost_per_task": {
            "total_tasks": total_tasks,
            "avg_cost_per_task_usd": avg_cost_per_task,
        },
        "reasoning_token_ratio": reasoning_ratio,
        "cost_sources": cost_sources,
        "session_id": session.get("session_id"),
    }
