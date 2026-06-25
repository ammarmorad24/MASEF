"""Model pricing table for cost estimation.

Costs are per 1K tokens in USD. Free-tier models have 0.0 pricing.
Override via COST_PRICING_OVERRIDES env var (JSON format).
"""

from __future__ import annotations

import json
import os
from typing import Any

# Default pricing per 1K tokens (USD) — prompt / completion
# Sources: official provider pricing pages as of 2026-03.
DEFAULT_PRICING: dict[str, dict[str, float]] = {
    # Project default (NVIDIA NIM)
    "google/diffusiongemma-26b-a4b-it": {"prompt": 0.0, "completion": 0.0},
    # Google Gemini
    "gemma-4-26b-a4b-it": {"prompt": 0.0, "completion": 0.0},
    "gemini-2.0-flash": {"prompt": 0.0, "completion": 0.0},
    "gemini-2.5-pro-preview-03-25": {"prompt": 0.0, "completion": 0.0},
    # OpenRouter models
    "openai/gpt-oss-120b": {"prompt": 0.015, "completion": 0.075},
    "openai/gpt-oss-20b": {"prompt": 0.002, "completion": 0.01},
    "openai/gpt-4o-mini": {"prompt": 0.00015, "completion": 0.0006},
    "openai/gpt-4o": {"prompt": 0.0025, "completion": 0.01},
    "anthropic/claude-3-haiku": {"prompt": 0.00025, "completion": 0.00125},
    "anthropic/claude-3.5-sonnet": {"prompt": 0.003, "completion": 0.015},
    # Groq models
    "llama-3.3-70b-versatile": {"prompt": 0.00059, "completion": 0.00079},
    # Cerebras models
    "qwen-3-235b-a22b-instruct-2507": {"prompt": 0.0, "completion": 0.0},
}


def _load_overrides() -> dict[str, dict[str, float]]:
    """Load pricing overrides from the COST_PRICING_OVERRIDES env var."""
    raw = os.environ.get("COST_PRICING_OVERRIDES", "")
    if not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


def get_pricing() -> dict[str, dict[str, float]]:
    """Return the merged pricing table (defaults + env overrides)."""
    pricing = dict(DEFAULT_PRICING)
    pricing.update(_load_overrides())
    return pricing


def estimate_cost(
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
    pricing_table: dict[str, dict[str, float]] | None = None,
) -> float:
    """Estimate cost in USD for a single model call.

    Falls back to 0.0 if the model is not in the pricing table.
    """
    table = pricing_table or get_pricing()
    rates = table.get(model_name)
    if rates is None:
        return 0.0
    prompt_cost = (prompt_tokens / 1000.0) * rates.get("prompt", 0.0)
    completion_cost = (completion_tokens / 1000.0) * rates.get("completion", 0.0)
    return round(prompt_cost + completion_cost, 8)


def extract_cost_from_trace(span: dict[str, Any]) -> float | None:
    """Attempt to extract actual cost from OpenRouter trace metadata.

    OpenRouter embeds cost in output_value.response_metadata.token_usage.cost
    or output_value.response_metadata.cost_details.
    """
    output_value = span.get("openinference", {}).get("output_value")
    if not output_value:
        return None

    # output_value may be a JSON string
    if isinstance(output_value, str):
        try:
            parsed = json.loads(output_value)
        except (json.JSONDecodeError, TypeError):
            return None
    elif isinstance(output_value, dict):
        parsed = output_value
    else:
        return None

    # Try nested cost paths
    metadata = parsed.get("response_metadata", {})
    if isinstance(metadata, dict):
        token_usage = metadata.get("token_usage", {})
        if isinstance(token_usage, dict):
            cost = token_usage.get("cost")
            if isinstance(cost, (int, float)):
                return float(cost)
        cost_details = metadata.get("cost_details", {})
        if isinstance(cost_details, dict):
            cost = cost_details.get("cost")
            if isinstance(cost, (int, float)):
                return float(cost)
    return None
