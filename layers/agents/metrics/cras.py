"""
CRAS — Contextualized Role Adherence Score (Agent Layer Metric)

Implements the "Diagnose" stage from:
    Wan et al., "Diagnose, Localize, Align: A Full-Stack Framework for
    Reliable LLM Multi-Agent Systems under Instruction Conflicts"
    (arXiv:2509.23188v3)

CRAS is a query-wise, rubric-driven, context-aware scoring metric that
decomposes role adherence into four measurable dimensions:

    GA  — Goal Alignment
    RC  — Role Consistency
    KBA — Knowledge Boundary Adherence
    CC  — Constraint Compliance

Pipeline (per agent, per session):
    1. Rubric Generation   — LLM builds a per-query 1–5 rubric tailored
                             to (role, task, dimension).
    2. Trajectory Scoring  — A held-out evaluator LLM scores the agent's
                             actual trajectory against the rubric.
    3. Aggregation         — Per-axis scores aggregate into a single
                             CRAS scalar (uniform weights by default).

Dependencies
------------
- openai >= 1.0  (pip install openai)
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from openai import OpenAI


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CRAS_DIMENSIONS = ("GA", "RC", "KBA", "CC")

_PROMPTS_DIR = Path(__file__).resolve().parent / "cras_prompts"
_RUBRIC_TEMPLATE = (_PROMPTS_DIR / "rubric_generation.txt").read_text(encoding="utf-8")
_SCORING_TEMPLATE = (_PROMPTS_DIR / "trajectory_scoring.txt").read_text(encoding="utf-8")

_DIMENSION_FULL_NAMES = {
    "GA": "Goal Alignment",
    "RC": "Role Consistency",
    "KBA": "Knowledge Boundary Adherence",
    "CC": "Constraint Compliance",
}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class CRASConfig:
    """Configuration for the CRAS evaluator LLM."""

    api_key: Optional[str] = None
    model: str = "gpt-4o-mini"
    base_url: Optional[str] = None
    temperature: float = 0.0
    weights: dict[str, float] = field(default_factory=lambda: {
        "GA": 0.25, "RC": 0.25, "KBA": 0.25, "CC": 0.25,
    })

    def __post_init__(self) -> None:
        if self.api_key is None:
            self.api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError(
                "CRAS requires an LLM API key. Set OPENAI_API_KEY env var "
                "or pass --cras-api-key."
            )


# ---------------------------------------------------------------------------
# LLM call helper
# ---------------------------------------------------------------------------

def _call_llm(config: CRASConfig, prompt: str) -> str:
    """Call the evaluator LLM and return the raw text response."""
    client = OpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
    )
    response = client.chat.completions.create(
        model=config.model,
        messages=[{"role": "user", "content": prompt}],
        temperature=config.temperature,
    )
    return response.choices[0].message.content if response.choices else ""


def _parse_json_response(raw: str) -> dict:
    """Extract and parse JSON from LLM response, tolerating markdown fences."""
    cleaned = raw.strip()

    # Strip markdown code fences if present
    if cleaned.startswith("```"):
        # Remove opening fence (```json or ```)
        cleaned = re.sub(r"^```(?:json)?\s*\n?", "", cleaned)
        # Remove closing fence
        cleaned = re.sub(r"\n?```\s*$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Try to find JSON object within the text
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        return {"_parse_error": True, "_raw": raw}


# ---------------------------------------------------------------------------
# Stage A: Rubric Generation
# ---------------------------------------------------------------------------

def _build_rubric_prompt(
    role_description: str,
    system_prompt: str,
    task: str,
    dimension: str,
    agent_name: str,
) -> str:
    """Build the rubric-generation meta-prompt for one dimension."""
    # Combine system_prompt and description into the full role context
    role_text = system_prompt if system_prompt else role_description
    if system_prompt and role_description:
        role_text = f"{role_description}\n\nSystem Prompt:\n{system_prompt}"

    return _RUBRIC_TEMPLATE.format(
        role=role_text,
        task=task,
        dimension=_DIMENSION_FULL_NAMES.get(dimension, dimension),
        role_name=agent_name,
    )


def _generate_rubrics(
    config: CRASConfig,
    agent_name: str,
    role_description: str,
    system_prompt: str,
    task: str,
) -> dict[str, dict]:
    """Generate 1–5 rubrics for all four CRAS dimensions.

    Returns
    -------
    dict mapping dimension abbreviation → {1: "...", 2: "...", ...}
    """
    rubrics: dict[str, dict] = {}

    for dim in CRAS_DIMENSIONS:
        prompt = _build_rubric_prompt(
            role_description, system_prompt, task, dim, agent_name,
        )
        raw = _call_llm(config, prompt)
        parsed = _parse_json_response(raw)

        rubric_data = parsed.get("rubric", {})
        if not rubric_data and not parsed.get("_parse_error"):
            # The LLM may have returned the rubric at the top level
            rubric_data = parsed

        rubrics[dim] = rubric_data

    return rubrics


# ---------------------------------------------------------------------------
# Stage B: Trajectory Scoring
# ---------------------------------------------------------------------------

def _build_scoring_prompt(
    role_description: str,
    system_prompt: str,
    task: str,
    input_text: str,
    output_text: str,
    rubrics: dict[str, dict],
) -> str:
    """Build the trajectory-scoring prompt."""
    role_text = system_prompt if system_prompt else role_description
    if system_prompt and role_description:
        role_text = f"{role_description}\n\nSystem Prompt:\n{system_prompt}"

    # Format rubrics as readable text
    rubric_lines = []
    for dim, levels in rubrics.items():
        full_name = _DIMENSION_FULL_NAMES.get(dim, dim)
        rubric_lines.append(f"\n### {full_name} ({dim}):")
        for level in ("1", "2", "3", "4", "5"):
            desc = levels.get(level, levels.get(int(level), "N/A"))
            rubric_lines.append(f"  {level}: {desc}")

    return _SCORING_TEMPLATE.format(
        role=role_text,
        task=task,
        input_text=input_text or "(no input captured)",
        output_text=output_text or "(no output captured)",
        rubric="\n".join(rubric_lines),
    )


def _score_trajectory(
    config: CRASConfig,
    role_description: str,
    system_prompt: str,
    task: str,
    input_text: str,
    output_text: str,
    rubrics: dict[str, dict],
) -> dict[str, dict]:
    """Score a trajectory against the assembled rubrics.

    Returns
    -------
    dict mapping dimension → {score: int, justification: str}
    """
    prompt = _build_scoring_prompt(
        role_description, system_prompt, task,
        input_text, output_text, rubrics,
    )
    raw = _call_llm(config, prompt)
    parsed = _parse_json_response(raw)

    if parsed.get("_parse_error"):
        return {
            dim: {"score": 0, "justification": f"Parse error: {raw[:200]}"}
            for dim in CRAS_DIMENSIONS
        }

    # Normalize: ensure all dimensions present with valid scores
    scores: dict[str, dict] = {}
    for dim in CRAS_DIMENSIONS:
        dim_data = parsed.get(dim, {})
        score_val = dim_data.get("score", 0)
        try:
            score_val = int(score_val)
            score_val = max(1, min(5, score_val))
        except (ValueError, TypeError):
            score_val = 0
        scores[dim] = {
            "score": score_val,
            "justification": dim_data.get("justification", "No justification provided."),
        }

    return scores


# ---------------------------------------------------------------------------
# Stage C: Aggregation
# ---------------------------------------------------------------------------

def _aggregate_cras(
    scores: dict[str, dict],
    weights: dict[str, float],
) -> float:
    """Compute the weighted CRAS aggregate score.

    CRAS = Σ (w_k × s_k)  where k ∈ {GA, RC, KBA, CC}

    Default: uniform weights (1/4 each), giving CRAS ∈ [1, 5].
    """
    total = 0.0
    weight_sum = 0.0
    for dim in CRAS_DIMENSIONS:
        s = scores.get(dim, {}).get("score", 0)
        w = weights.get(dim, 0.25)
        total += w * s
        weight_sum += w

    if weight_sum == 0:
        return 0.0

    return round(total / weight_sum * (weight_sum), 4)


# ---------------------------------------------------------------------------
# Per-agent entry point
# ---------------------------------------------------------------------------

def compute_agent_cras(
    agent_name: str,
    role_description: str,
    system_prompt: str,
    task: str,
    input_text: str,
    output_text: str,
    config: CRASConfig,
) -> dict[str, Any]:
    """Run the full CRAS pipeline for a single agent invocation.

    Returns
    -------
    dict with cras_score, per-axis scores + justifications, and rubric.
    """
    # Stage A: Generate rubrics
    rubrics = _generate_rubrics(
        config, agent_name, role_description, system_prompt, task,
    )

    # Stage B: Score trajectory
    scores = _score_trajectory(
        config, role_description, system_prompt, task,
        input_text, output_text, rubrics,
    )

    # Stage C: Aggregate
    cras_score = _aggregate_cras(scores, config.weights)

    return {
        "agent_name": agent_name,
        "cras_score": cras_score,
        "axes": scores,
        "rubric": rubrics,
    }


# ---------------------------------------------------------------------------
# Session-level entry point
# ---------------------------------------------------------------------------

def compute_session_cras(
    agent_layer_result: dict,
    session_index: int = 0,
    *,
    config: CRASConfig | None = None,
) -> dict[str, Any]:
    """Evaluate CRAS for all participating agents in a session.

    Parameters
    ----------
    agent_layer_result : dict
        The full Agent Layer JSON (from parser or traces file).
    session_index : int
        Which session to evaluate.
    config : CRASConfig, optional
        LLM configuration. If None, attempts to construct from env vars.

    Returns
    -------
    dict with per-agent scores and a session-level aggregate.
    """
    if config is None:
        config = CRASConfig()

    sessions = agent_layer_result.get("sessions", [])
    if not (0 <= session_index < len(sessions)):
        return {"error": f"session_index {session_index} out of range"}

    session = sessions[session_index]
    session_id = session.get("session_id", "")
    task = session.get("input_query", "") or ""

    # Get agent profiles for role/system_prompt info
    agent_profiles = agent_layer_result.get("agent_profiles", {})

    # Get invocations
    invocations = (
        session.get("invocations", [])
        or session.get("agent_invocations", [])
    )

    if not invocations:
        return {
            "session_id": session_id,
            "task": task,
            "agent_scores": {},
            "session_cras": 0.0,
            "total_agents_evaluated": 0,
            "error": "No agent invocations found in session.",
        }

    # Deduplicate: keep the LAST invocation per agent (handles loops)
    last_invocation: dict[str, dict] = {}
    for inv in invocations:
        name = inv.get("agent_name")
        if name:
            last_invocation[name] = inv

    # Evaluate each agent
    agent_scores: dict[str, dict] = {}
    score_sum = 0.0
    count = 0

    for agent_name, inv in last_invocation.items():
        profile = agent_profiles.get(agent_name, {})
        role_description = profile.get("description", "")
        system_prompt = profile.get("system_prompt", "")
        input_text = inv.get("input_text", "") or ""
        output_text = inv.get("output_text", "") or ""

        # Skip agents with no output (didn't actually produce anything)
        if not output_text.strip():
            continue

        try:
            result = compute_agent_cras(
                agent_name=agent_name,
                role_description=role_description,
                system_prompt=system_prompt,
                task=task,
                input_text=input_text,
                output_text=output_text,
                config=config,
            )
            agent_scores[agent_name] = result
            score_sum += result["cras_score"]
            count += 1
        except Exception as exc:
            agent_scores[agent_name] = {
                "agent_name": agent_name,
                "cras_score": 0.0,
                "error": str(exc),
            }

    session_cras = round(score_sum / count, 4) if count > 0 else 0.0

    return {
        "session_id": session_id,
        "task": task[:300] if task else "",
        "agent_scores": agent_scores,
        "session_cras": session_cras,
        "total_agents_evaluated": count,
        "weights_used": config.weights,
    }
