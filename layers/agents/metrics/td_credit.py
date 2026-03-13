"""
TD(λ) Credit Assignment — Cross-Layer Temporal Metric  (v4)

Treats a multi-agent conversation as a reinforcement-learning trajectory
and applies Temporal Difference learning with eligibility traces to assign
credit to each agent based on their causal contribution to the episode
outcome — from a single episode, no re-runs.

The conversation IS the trajectory:
  - Each agent turn is a step.
  - The conversation context at each step is the state (embedded vector).
  - An automatic reward signal scores each step from embedding geometry.
  - TD(λ) propagates credit backwards through time via eligibility traces.

Reward dimensions (all embedding-based, no LLM judge):
  1. Relevance     — did this turn move the conversation toward the task?
  2. Novelty       — did this agent introduce new information?
  3. Precision     — how directed / substantial was the state change?
  4. Consistency   — is this turn coherent with the recent conversation
                     context?  (sliding window, not full trajectory mean)
  5. Self-progress — for repeated agents: did they improve over their own
                     prior output?  (captures revision-loop quality gains)
  6. Tool bonus    — reward for successful tool use, penalty for failure
                     (makes tool-dependent agents accountable)
  7. Groundedness  — does the agent's output stay grounded in its tool
                     results?  (catches confabulation / hallucination)

v4 improvements over v3:
  • Monte Carlo returns — replaces the unreliable single-episode V(s)
    bootstraps with exact discounted returns G_t computed from the full
    known trajectory.
  • Orchestrator baseline subtraction — t=0 reward is measured as delta
    above a null-agent baseline so the orchestrator doesn't get a free win.
  • Groundedness dimension — 7th reward signal comparing agent output
    against its own tool results.
  • Profile sensitivity report — re-run under all 4 task profiles;
    rank stability / variance reported per agent.
  • User-overridable profile — callers can pass ``task_profile=`` to
    bypass the automatic keyword classifier.
  • Per-turn credit normalisation — ``credit_per_turn`` divides
    accumulated credit by appearance count so iteration ≠ credit.
  • Lambda ensemble — runs TD(λ) at λ = {0.0, 0.5, 0.8, 1.0} and
    reports per-agent credit variance as a confidence indicator.

All dimensions are Z-score normalised across the trajectory before
weighting, so no single dimension dominates the composite reward.

Works from: Agent Layer + Tool Layer + Raw Trace (cross-layer).
Requires: sentence-transformers, numpy.

Reference:
  Sutton & Barto (2018) §12  Eligibility Traces.
  The same mechanism that explains dopamine signaling in biological
  reward learning applies directly to multi-agent credit assignment.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Optional

# Lazy imports for optional heavy dependencies
_np = None
_SentenceTransformer = None


def _get_np():
    global _np
    if _np is None:
        import numpy as np
        _np = np
    return _np


def _get_embedding_model(model_name: str = "all-MiniLM-L6-v2"):
    global _SentenceTransformer
    if _SentenceTransformer is None:
        from sentence_transformers import SentenceTransformer
        _SentenceTransformer = SentenceTransformer(model_name)
    return _SentenceTransformer


# ─────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────

@dataclass
class TrajectoryStep:
    """One step in the MAS trajectory (one agent turn)."""
    step_index: int
    agent_name: str
    input_text: str          # what the agent received
    output_text: str         # what the agent produced
    tool_results: list[str]  # raw tool results this agent received (ground truth)
    start_time: Optional[str] = None
    duration_ms: Optional[float] = None
    tool_calls_ok: int = 0   # number of successful tool invocations
    tool_calls_fail: int = 0 # number of failed tool invocations


@dataclass
class TDResult:
    """Per-step TD computation result."""
    step_index: int
    agent_name: str
    state_value: float           # V(S_t) after learning
    mc_return: float             # G_t — exact Monte-Carlo return
    reward: float                # R_t (composite reward at this step)
    td_error: float              # δ_t = G_t - V(S_t)
    eligibility: float           # e(S_t) at this step
    credit: float                # |δ_t| · e(S_t) — raw credit
    reward_components: dict      # per-dimension breakdown


@dataclass
class AgentCredit:
    """Aggregated credit for one agent."""
    agent_name: str
    total_credit: float          # normalised to [0, 1] across all agents
    credit_per_turn: float       # total_credit / steps_acted — iteration-normalised
    raw_credit: float            # un-normalised sum of |δ| · e
    steps_acted: int             # number of turns this agent took
    avg_reward: float            # mean reward across this agent's turns
    avg_td_error: float          # mean TD error across this agent's turns
    peak_credit_step: int        # step index where this agent contributed most
    credit_variance: float       # variance across λ ensemble — confidence indicator


# ─────────────────────────────────────────────────────────────────
# Trajectory extraction from MASEF layers
# ─────────────────────────────────────────────────────────────────

def _build_node_to_agent(agent_layer: dict) -> dict[str, str]:
    """Map framework_node → agent_name from agent layer profiles."""
    mapping: dict[str, str] = {}
    for agent_name, profile in agent_layer.get("agent_profiles", {}).items():
        node = profile.get("framework_node", "")
        if node:
            mapping[node] = agent_name
        mapping[agent_name] = agent_name
    return mapping


def _extract_agent_span_data(
    raw_trace: dict,
    node_to_agent: dict[str, str],
) -> list[dict]:
    """Extract ordered agent spans from the raw trace.

    Returns a list of dicts sorted by start_time, each with:
      agent_name, input_value, output_value, start_time, duration_ms, span_id
    """
    agent_spans = []
    for session in raw_trace.get("sessions", []):
        for span in session.get("spans", []):
            name = span.get("name", "")
            oi = span.get("openinference", {})

            # Skip tool spans, root query span, LLM spans
            if name.startswith("tool:"):
                continue
            if span.get("parent_span_id") is None:
                continue  # root span
            attrs = span.get("attributes", {})
            if attrs.get("openinference.span.kind") in ("TOOL", "LLM"):
                continue
            # Skip LLM-like spans
            if "chatopenai" in name.lower() or "chatanthropic" in name.lower():
                continue

            agent_name = node_to_agent.get(name)
            if agent_name is None:
                continue

            output = oi.get("output_value") or ""
            input_val = oi.get("input_value") or ""

            agent_spans.append({
                "agent_name": agent_name,
                "input_value": input_val,
                "output_value": output,
                "start_time": span.get("start_time", ""),
                "duration_ms": span.get("duration_ms"),
                "span_id": span.get("span_id", ""),
            })

    # Sort by start_time
    agent_spans.sort(key=lambda s: s["start_time"])
    return agent_spans


def _get_agent_tool_results(
    tool_layer: dict,
    session_index: int = 0,
) -> tuple[dict[str, list[str]], dict[str, tuple[int, int]]]:
    """Get per-agent successful tool result strings from the Tool Layer.

    Returns:
        results  : agent_name → [result_string, ...]
        tool_stats : agent_name → (ok_count, fail_count)
    """
    results: dict[str, list[str]] = {}
    tool_stats: dict[str, tuple[int, int]] = {}
    sessions = tool_layer.get("sessions", [])
    if not sessions or session_index >= len(sessions):
        return results, tool_stats

    session = sessions[session_index]

    # Rich parser format: sessions[].agent_knowledge
    knowledge = session.get("agent_knowledge", {})
    if knowledge:
        for agent_name, info in knowledge.items():
            tool_results = info.get("tool_results", [])
            ok = [t.get("result", "") for t in tool_results if t.get("status") == "success"]
            fail_count = sum(1 for t in tool_results if t.get("status") != "success")
            results[agent_name] = ok
            tool_stats[agent_name] = (len(ok), fail_count)
        return results, tool_stats

    # Unified traces format: sessions[].invocations
    for inv in session.get("invocations", []):
        agent_name = inv.get("calling_agent", "")
        if not agent_name:
            continue
        results.setdefault(agent_name, [])
        ok_count, fail_count = tool_stats.get(agent_name, (0, 0))
        if inv.get("status") == "success":
            ok_count += 1
            results[agent_name].append(inv.get("result", ""))
        else:
            fail_count += 1
        tool_stats[agent_name] = (ok_count, fail_count)

    return results, tool_stats


def build_trajectory(
    agent_layer: dict,
    tool_layer: dict,
    raw_trace: dict,
    session_index: int = 0,
) -> list[TrajectoryStep]:
    """Build an ordered trajectory of agent turns from MASEF layer data.

    Each step captures: who acted, what they received, what they produced,
    and what ground-truth tool data they had access to.
    """
    node_to_agent = _build_node_to_agent(agent_layer)
    agent_spans = _extract_agent_span_data(raw_trace, node_to_agent)
    agent_tools, tool_stats = _get_agent_tool_results(tool_layer, session_index)

    # Get the task query from agent layer session
    sessions = agent_layer.get("sessions", [])
    task_query = ""
    if sessions and session_index < len(sessions):
        task_query = sessions[session_index].get("input_query", "") or ""

    trajectory: list[TrajectoryStep] = []
    for i, span in enumerate(agent_spans):
        agent = span["agent_name"]
        ok_count, fail_count = tool_stats.get(agent, (0, 0))
        trajectory.append(TrajectoryStep(
            step_index=i,
            agent_name=agent,
            input_text=span["input_value"],
            output_text=span["output_value"],
            tool_results=agent_tools.get(agent, []),
            start_time=span["start_time"],
            duration_ms=span["duration_ms"],
            tool_calls_ok=ok_count,
            tool_calls_fail=fail_count,
        ))

    return trajectory


# ─────────────────────────────────────────────────────────────────
# State embedding
# ─────────────────────────────────────────────────────────────────

def _build_state_texts(
    trajectory: list[TrajectoryStep],
    task_query: str,
) -> list[str]:
    """Build cumulative conversation-state text at each step.

    State at step t = task query + all outputs up to and including step t.
    This mirrors what a downstream agent would "see" at that point.
    """
    states = []
    cumulative = f"Task: {task_query}\n" if task_query else ""
    for step in trajectory:
        # Include tool results as part of the state (ground truth available)
        tool_ctx = ""
        if step.tool_results:
            tool_ctx = " [Tool data: " + "; ".join(
                r[:200] for r in step.tool_results
            ) + "]"
        cumulative += f"\n{step.agent_name}: {step.output_text[:500]}{tool_ctx}\n"
        states.append(cumulative.strip())
    return states


def embed_states(
    state_texts: list[str],
    model_name: str = "all-MiniLM-L6-v2",
) -> Any:
    """Embed state texts into vectors using a sentence transformer.

    Returns numpy ndarray shape (T, D) where T = number of steps, D = embedding dim.
    """
    np = _get_np()
    model = _get_embedding_model(model_name)
    embeddings = model.encode(state_texts, convert_to_numpy=True, show_progress_bar=False)
    return embeddings


# ─────────────────────────────────────────────────────────────────
# Task profile inference (auto-weight the reward dimensions)
# ─────────────────────────────────────────────────────────────────

# Keyword sets for task classification
_RESEARCH_KEYWORDS = {
    "research", "analysis", "study", "investigate", "explore", "survey",
    "compare", "review", "examine", "evaluate", "assess", "paper",
}
_FACTUAL_KEYWORDS = {
    "lookup", "find", "check", "status", "query", "retrieve", "search",
    "transaction", "order", "account", "database", "record",
}
_CREATIVE_KEYWORDS = {
    "write", "create", "generate", "draft", "compose", "design",
    "synthesize", "produce", "develop", "build",
}

# Profile descriptions for embedding-based classification
_PROFILE_DESCRIPTIONS: dict[str, str] = {
    "research": (
        "Research, analysis, investigation, study, survey, literature review, "
        "academic exploration, comparative evaluation, data examination"
    ),
    "factual": (
        "Lookup, retrieve, check status, query database, find record, "
        "transaction details, account information, factual search"
    ),
    "creative": (
        "Write, create, generate, draft, compose, design, synthesize, "
        "produce content, develop ideas, build something new"
    ),
    "balanced": (
        "General purpose task, help with a question, assist with work, "
        "solve a problem, provide information"
    ),
}

# Cached profile embeddings (computed once on first use)
_profile_embeddings_cache: dict[str, Any] = {}

# All four profiles — used for sensitivity report
_ALL_PROFILES: dict[str, dict[str, float]] = {
    "balanced": {
        "relevance": 0.30,
        "novelty": 0.25,
        "precision": 0.25,
        "consistency": 0.20,
    },
    "research": {
        "relevance": 0.30,
        "novelty": 0.35,
        "precision": 0.20,
        "consistency": 0.15,
    },
    "factual": {
        "relevance": 0.35,
        "novelty": 0.10,
        "precision": 0.40,
        "consistency": 0.15,
    },
    "creative": {
        "relevance": 0.25,
        "novelty": 0.30,
        "precision": 0.15,
        "consistency": 0.30,
    },
}


def infer_task_profile(task_query: str) -> tuple[str, dict[str, float], float]:
    """Infer reward dimension weights from the task text.

    Uses a two-stage classifier:
      1. Embedding similarity — compare task query embedding against
         profile description embeddings.  This handles nuanced / novel
         queries that don't contain exact keywords.
      2. Keyword fallback — if the embedding model isn't loaded or the
         margin is too thin, use keyword overlap as a tiebreaker.

    Confidence = cosine margin between the top-1 and top-2 profiles,
    normalised to [0, 1].  A margin near 0 means the task is ambiguous;
    a margin near 0.5+ means the classification is strong.

    Returns:
        profile_name : str   — "balanced", "research", "factual", "creative"
        weights      : dict  — keys: relevance, novelty, precision, consistency
                               (all sum to 1.0)
        confidence   : float — how confident the classifier is (0–1)
    """
    global _profile_embeddings_cache
    np = _get_np()

    if not task_query or not task_query.strip():
        return "balanced", _ALL_PROFILES["balanced"].copy(), 0.0

    # ── Stage 1: embedding-based classification ──
    try:
        model = _get_embedding_model()

        # Cache profile description embeddings (computed once)
        if not _profile_embeddings_cache:
            for pname, pdesc in _PROFILE_DESCRIPTIONS.items():
                _profile_embeddings_cache[pname] = model.encode(
                    [pdesc], convert_to_numpy=True, show_progress_bar=False
                )[0]

        query_emb = model.encode(
            [task_query], convert_to_numpy=True, show_progress_bar=False
        )[0]

        # Compute similarities
        sims: dict[str, float] = {}
        for pname, pemb in _profile_embeddings_cache.items():
            sims[pname] = _cosine_sim(query_emb, pemb)

        # Sort by similarity descending
        ranked = sorted(sims.items(), key=lambda x: x[1], reverse=True)
        best_name, best_sim = ranked[0]
        second_sim = ranked[1][1] if len(ranked) > 1 else 0.0

        # Confidence = normalised margin between top-1 and top-2
        # Typical cosine sims are in [0.2, 0.8], so a margin of 0.05+
        # is meaningful.  We scale by 10x and cap at 1.0.
        margin = best_sim - second_sim
        confidence = round(min(margin * 10.0, 1.0), 2)

        # If margin is too thin (<0.01), fall through to keyword tiebreak
        if margin >= 0.01:
            return best_name, _ALL_PROFILES[best_name].copy(), confidence

    except Exception:
        pass  # Fall through to keyword fallback

    # ── Stage 2: keyword fallback ──
    q = task_query.lower()
    words = set(re.findall(r'\w+', q))

    research_hits = len(words & _RESEARCH_KEYWORDS)
    factual_hits = len(words & _FACTUAL_KEYWORDS)
    creative_hits = len(words & _CREATIVE_KEYWORDS)

    total_hits = research_hits + factual_hits + creative_hits
    best = max(research_hits, factual_hits, creative_hits)

    if total_hits == 0 or best == 0:
        return "balanced", _ALL_PROFILES["balanced"].copy(), 0.0

    confidence = round(best / max(total_hits, 1), 2)

    if research_hits > max(factual_hits, creative_hits):
        return "research", _ALL_PROFILES["research"].copy(), confidence
    elif factual_hits > max(research_hits, creative_hits):
        return "factual", _ALL_PROFILES["factual"].copy(), confidence
    elif creative_hits > max(research_hits, factual_hits):
        return "creative", _ALL_PROFILES["creative"].copy(), confidence

    return "balanced", _ALL_PROFILES["balanced"].copy(), 0.0


# ─────────────────────────────────────────────────────────────────
# Reward computation (embedding-based, no LLM judge)
# ─────────────────────────────────────────────────────────────────

def _cosine_sim(a, b) -> float:
    """Cosine similarity between two vectors."""
    np = _get_np()
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-10 or norm_b < 1e-10:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def _z_normalise(vals: list[float]) -> list[float]:
    """Z-score normalise a list.  Returns zeros if no variance."""
    np = _get_np()
    arr = np.array(vals, dtype=float)
    mu = float(np.mean(arr))
    std = float(np.std(arr))
    if std < 1e-10:
        return [0.0] * len(vals)
    return [float((v - mu) / std) for v in vals]


def compute_step_rewards(
    state_embeddings: Any,
    task_embedding: Any,
    trajectory: list[TrajectoryStep],
    weights: dict[str, float],
    model_name: str = "all-MiniLM-L6-v2",
    *,
    _output_embeddings: Any = None,
    _tool_result_embeddings: dict[int, Any] | None = None,
) -> list[dict[str, float]]:
    """Compute per-step rewards from seven embedding-based dimensions.

    Dimensions:
      1. relevance     — cosine delta toward task (with baseline subtraction
                         at t=0 so the orchestrator doesn't get a free win)
      2. novelty       — dissimilarity to prior outputs × density
      3. precision     — magnitude of state-space delta
      4. consistency   — coherence with recent context (sliding window)
      5. self_progress — improvement over the agent's own prior output
      6. tool_bonus    — reward for successful tool use, penalty for failures
      7. groundedness  — does output stay grounded in tool results?

    All raw dimension vectors are Z-score normalised across the trajectory
    before applying weights, so no single dimension can dominate.

    Parameters
    ----------
    state_embeddings : ndarray, shape (T, D)
    task_embedding : ndarray, shape (D,)
    trajectory : list[TrajectoryStep]
    weights : dict  — keys: relevance, novelty, precision, consistency
    model_name : str
    _output_embeddings : ndarray, optional
        Pre-computed output embeddings to avoid re-encoding (used by
        sensitivity report for 4× speedup).
    _tool_result_embeddings : dict[int, ndarray], optional
        Pre-computed tool result embeddings.

    Returns
    -------
    list[dict] with keys: reward, relevance, novelty, precision,
                          consistency, self_progress, tool_bonus, groundedness.
    """
    np = _get_np()
    model = _get_embedding_model(model_name)
    T = len(trajectory)

    # Use pre-computed embeddings if provided, otherwise encode
    if _output_embeddings is not None:
        output_embeddings = _output_embeddings
    else:
        step_outputs = [step.output_text[:500] for step in trajectory]
        output_embeddings = model.encode(step_outputs, convert_to_numpy=True, show_progress_bar=False)

    # ── Baseline for t=0 subtraction ──
    # A "null agent" at t=0 just echoes the task query — sim to task = 1.0.
    # Subtract this so the orchestrator's reward measures its *delta above
    # doing nothing*, not the structural fact that it defined the task.
    null_baseline_sim = 1.0  # cosine(task_emb, task_emb)

    # Information density factors (novelty weighting)
    output_word_counts = [len(step.output_text.split()) for step in trajectory]
    median_wc = float(sorted(output_word_counts)[T // 2]) if T > 0 else 1.0
    density_factors = [min(wc / max(median_wc, 1.0), 1.0) for wc in output_word_counts]

    # Embed tool results per-agent for groundedness computation
    if _tool_result_embeddings is not None:
        tool_result_embeddings = _tool_result_embeddings
    else:
        tool_result_embeddings: dict[int, Any] = {}
        for t in range(T):
            step = trajectory[t]
            if step.tool_results:
                combined = " ".join(r[:300] for r in step.tool_results)
                if combined.strip():
                    emb = model.encode([combined], convert_to_numpy=True,
                                       show_progress_bar=False)[0]
                    tool_result_embeddings[t] = emb

    # Track each agent's prior output index for self-progress
    agent_last_step: dict[str, int] = {}

    # ── Pass 1: compute raw dimension values ──
    raw_relevance: list[float] = []
    raw_novelty: list[float] = []
    raw_precision: list[float] = []
    raw_consistency: list[float] = []
    raw_self_progress: list[float] = []
    raw_tool_bonus: list[float] = []
    raw_groundedness: list[float] = []

    for t in range(T):
        step = trajectory[t]

        # 1. Relevance (with baseline subtraction at t=0)
        sim_curr = _cosine_sim(state_embeddings[t], task_embedding)
        if t > 0:
            sim_prev = _cosine_sim(state_embeddings[t - 1], task_embedding)
            relevance = sim_curr - sim_prev
        else:
            # Baseline subtraction: delta above null-agent state
            output_task_sim = _cosine_sim(output_embeddings[0], task_embedding)
            baseline_relevance = sim_curr - null_baseline_sim
            # Blend: 50% state delta above baseline, 50% output alignment
            relevance = 0.5 * baseline_relevance + 0.5 * output_task_sim

        # 2. Novelty (density-weighted)
        if t == 0:
            # How different is the output from just restating the task?
            novelty = (1.0 - _cosine_sim(output_embeddings[0], task_embedding)) * density_factors[t]
        else:
            max_sim_prev = max(
                _cosine_sim(output_embeddings[t], output_embeddings[j])
                for j in range(t)
            )
            novelty = (1.0 - max_sim_prev) * density_factors[t]

        # 3. Precision (state delta magnitude)
        if t > 0:
            delta = state_embeddings[t] - state_embeddings[t - 1]
            delta_norm = float(np.linalg.norm(delta))
            avg_norm = float(np.mean(np.linalg.norm(state_embeddings, axis=1)))
            precision = min(delta_norm / max(avg_norm, 1e-10), 1.0)
        else:
            delta_0 = state_embeddings[0] - task_embedding
            delta_0_norm = float(np.linalg.norm(delta_0))
            avg_norm = float(np.mean(np.linalg.norm(state_embeddings, axis=1)))
            precision = min(delta_0_norm / max(avg_norm, 1e-10), 1.0)

        # 4. Consistency (coherence with recent context — sliding window)
        #    Uses a window of the last W steps instead of the full trajectory
        #    centroid, so later steps don't all converge to ~0.99.
        W = 3  # window size
        if t == 0:
            consistency = _cosine_sim(state_embeddings[0], task_embedding)
        else:
            window_start = max(0, t - W + 1)
            window_states = state_embeddings[window_start: t + 1]
            window_mean = np.mean(window_states, axis=0)
            consistency = _cosine_sim(state_embeddings[t], window_mean)

        # 5. Self-progress
        agent = step.agent_name
        if agent in agent_last_step:
            prev_t = agent_last_step[agent]
            prev_task_sim = _cosine_sim(output_embeddings[prev_t], task_embedding)
            curr_task_sim = _cosine_sim(output_embeddings[t], task_embedding)
            task_improvement = curr_task_sim - prev_task_sim
            self_delta = 1.0 - _cosine_sim(output_embeddings[t], output_embeddings[prev_t])
            self_progress = (task_improvement + self_delta) * 0.5
        else:
            self_progress = 0.0
        agent_last_step[agent] = t

        # 6. Tool bonus
        total_tool_calls = step.tool_calls_ok + step.tool_calls_fail
        if total_tool_calls > 0:
            success_rate = step.tool_calls_ok / total_tool_calls
            tool_bonus = success_rate - 0.5
        else:
            tool_bonus = 0.0

        # 7. Groundedness — does the agent's output stay grounded in
        #    the tool results it received?  High sim = grounded.
        #    Low sim = the agent may be confabulating.
        if t in tool_result_embeddings:
            groundedness = _cosine_sim(
                output_embeddings[t], tool_result_embeddings[t]
            )
        else:
            groundedness = 0.0  # no tool results → neutral

        raw_relevance.append(relevance)
        raw_novelty.append(novelty)
        raw_precision.append(precision)
        raw_consistency.append(consistency)
        raw_self_progress.append(self_progress)
        raw_tool_bonus.append(tool_bonus)
        raw_groundedness.append(groundedness)

    # ── Pass 2: Z-score normalise each dimension across trajectory ──
    z_relevance = _z_normalise(raw_relevance)
    z_novelty = _z_normalise(raw_novelty)
    z_precision = _z_normalise(raw_precision)
    z_consistency = _z_normalise(raw_consistency)
    z_self_progress = _z_normalise(raw_self_progress)
    z_tool_bonus = _z_normalise(raw_tool_bonus)
    z_groundedness = _z_normalise(raw_groundedness)

    # ── Pass 3: compute composite rewards ──
    # Fixed internal weights for auxiliary dimensions:
    #   self_progress  0.08,  tool_bonus 0.08,  groundedness 0.04
    # The remaining 0.80 goes to the 4 main dims via task profile.
    w_main = 0.80
    w_self = 0.08
    w_tool = 0.08
    w_ground = 0.04

    rewards = []
    for t in range(T):
        composite = (
            w_main * weights["relevance"] * z_relevance[t]
            + w_main * weights["novelty"] * z_novelty[t]
            + w_main * weights["precision"] * z_precision[t]
            + w_main * weights["consistency"] * z_consistency[t]
            + w_self * z_self_progress[t]
            + w_tool * z_tool_bonus[t]
            + w_ground * z_groundedness[t]
        )

        rewards.append({
            "reward": round(composite, 6),
            "relevance": round(raw_relevance[t], 6),
            "novelty": round(raw_novelty[t], 6),
            "precision": round(raw_precision[t], 6),
            "consistency": round(raw_consistency[t], 6),
            "self_progress": round(raw_self_progress[t], 6),
            "tool_bonus": round(raw_tool_bonus[t], 6),
            "groundedness": round(raw_groundedness[t], 6),
        })

    return rewards


# ─────────────────────────────────────────────────────────────────
# Monte Carlo returns
# ─────────────────────────────────────────────────────────────────

def _compute_mc_returns(rewards: list[float], gamma: float) -> list[float]:
    """Compute exact discounted Monte-Carlo returns from full trajectory.

    G_t = Σ_{k=0}^{T-1-t}  γ^k · R_{t+k}

    Since we have the full trajectory at evaluation time we *already know*
    all future rewards, so we compute exact returns instead of relying on
    bootstrapped TD estimates that can't converge from a single episode.
    """
    T = len(rewards)
    if T == 0:
        return []
    G = [0.0] * T
    G[T - 1] = rewards[T - 1]
    for t in range(T - 2, -1, -1):
        G[t] = rewards[t] + gamma * G[t + 1]
    return G


# ─────────────────────────────────────────────────────────────────
# TD(λ) with eligibility traces + Monte Carlo targets
# ─────────────────────────────────────────────────────────────────

def run_td_lambda(
    rewards: list[float],
    gamma: float = 0.95,
    lambda_: float = 0.80,
    alpha: float = 0.10,
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Run TD(λ) on a reward sequence with Monte Carlo return targets.

    Uses **backward-view** TD(λ) with accumulating eligibility traces.
    The TD error is computed against the exact Monte-Carlo return G_t
    rather than the bootstrapped next-state estimate, solving the
    single-episode convergence problem.

      δ_t = G_t − V(S_t)

    Effective eligibility is then computed via a backward pass:

      effective_e(t) = Σ_{t'>=t}  (γλ)^{t'-t} · |δ_{t'}|

    Parameters
    ----------
    rewards : list[float]
        R_t for t = 0..T-1.
    gamma, lambda_, alpha : float
        Standard TD(λ) hyperparameters.

    Returns
    -------
    values       : list[float]  V(S_t) after one pass of learning
    td_errors    : list[float]  δ_t at each step
    effective_e  : list[float]  effective eligibility (credit weight)
    mc_returns   : list[float]  G_t at each step
    """
    T = len(rewards)
    if T == 0:
        return [], [], [], []

    # ── Monte Carlo returns (exact) ──
    mc_returns = _compute_mc_returns(rewards, gamma)

    # ── Forward pass: TD(λ) value updates ──
    V = [0.0] * (T + 1)  # V[T] = 0 (terminal)
    e = [0.0] * T
    td_errors = [0.0] * T

    for t in range(T):
        # TD error against MC return (not bootstrapped V[t+1])
        delta = mc_returns[t] - V[t]
        td_errors[t] = delta

        # Decay all traces, then increment the current state
        for s in range(T):
            e[s] *= gamma * lambda_
        e[t] += 1.0

        # Update all value estimates
        for s in range(T):
            V[s] += alpha * delta * e[s]

    # ── Backward pass: compute effective eligibility ──
    effective_e = [0.0] * T
    running = 0.0
    for t in range(T - 1, -1, -1):
        running = abs(td_errors[t]) + gamma * lambda_ * running
        effective_e[t] = running

    # Normalise effective_e to [0, 1] for interpretability
    max_e = max(effective_e) if effective_e else 1.0
    if max_e > 1e-12:
        effective_e = [x / max_e for x in effective_e]

    return V[:T], td_errors, effective_e, mc_returns


# ─────────────────────────────────────────────────────────────────
# Credit assignment
# ─────────────────────────────────────────────────────────────────

def assign_credit(
    trajectory: list[TrajectoryStep],
    td_errors: list[float],
    eligibilities: list[float],
) -> dict[str, AgentCredit]:
    """Assign credit to each agent from TD errors and eligibility.

    credit(agent) = Σ_t  e(t) · |δ_t|   for all t where agent acted.

    Additionally computes credit_per_turn = total_credit / steps_acted
    to prevent iteration count from inflating credit.

    Normalised so total_credits sum to 1.0.
    """
    T = len(trajectory)
    if T == 0:
        return {}

    # Accumulate raw credit per agent
    agent_raw: dict[str, float] = {}
    agent_steps: dict[str, list[int]] = {}
    agent_td_errors: dict[str, list[float]] = {}

    for t in range(T):
        agent = trajectory[t].agent_name
        raw = eligibilities[t] * abs(td_errors[t])
        agent_raw[agent] = agent_raw.get(agent, 0.0) + raw
        agent_steps.setdefault(agent, []).append(t)
        agent_td_errors.setdefault(agent, []).append(td_errors[t])

    # Normalise
    total_raw = sum(agent_raw.values())
    if total_raw < 1e-12:
        n_agents = len(agent_raw)
        norm = {a: 1.0 / max(n_agents, 1) for a in agent_raw}
    else:
        norm = {a: v / total_raw for a, v in agent_raw.items()}

    # Build AgentCredit objects
    credits: dict[str, AgentCredit] = {}
    for agent in agent_raw:
        steps = agent_steps[agent]
        td_errs = agent_td_errors[agent]
        n_steps = len(steps)

        step_credits = [
            (t, abs(td_errors[t]) * eligibilities[t]) for t in steps
        ]
        peak_step = max(step_credits, key=lambda x: x[1])[0]

        credits[agent] = AgentCredit(
            agent_name=agent,
            total_credit=round(norm[agent], 6),
            credit_per_turn=round(norm[agent] / max(n_steps, 1), 6),
            raw_credit=round(agent_raw[agent], 6),
            steps_acted=n_steps,
            avg_reward=0.0,  # filled by caller
            avg_td_error=round(sum(td_errs) / len(td_errs), 6) if td_errs else 0.0,
            peak_credit_step=peak_step,
            credit_variance=0.0,  # filled by lambda ensemble
        )

    return credits


# ─────────────────────────────────────────────────────────────────
# Lambda ensemble (confidence estimation)
# ─────────────────────────────────────────────────────────────────

def _run_lambda_ensemble(
    rewards: list[float],
    trajectory: list[TrajectoryStep],
    gamma: float,
    alpha: float,
) -> dict[str, float]:
    """Run TD(λ) at multiple λ values and return per-agent credit variance.

    High variance = the agent's credit ranking is sensitive to the
    credit horizon parameter → low confidence.
    Low variance = stable credit regardless of λ → high confidence.
    """
    np = _get_np()
    lambdas = [0.0, 0.5, 0.8, 1.0]

    agent_credits_per_lambda: dict[str, list[float]] = {}

    for lam in lambdas:
        _, td_errors, eligibilities, _ = run_td_lambda(
            rewards, gamma=gamma, lambda_=lam, alpha=alpha
        )
        agent_raw: dict[str, float] = {}
        for t in range(len(trajectory)):
            agent = trajectory[t].agent_name
            raw = eligibilities[t] * abs(td_errors[t])
            agent_raw[agent] = agent_raw.get(agent, 0.0) + raw

        total = sum(agent_raw.values())
        for agent, raw in agent_raw.items():
            c = raw / max(total, 1e-12)
            agent_credits_per_lambda.setdefault(agent, []).append(c)

    variances: dict[str, float] = {}
    for agent, credits_list in agent_credits_per_lambda.items():
        arr = np.array(credits_list)
        variances[agent] = round(float(np.var(arr)), 6)

    return variances


# ─────────────────────────────────────────────────────────────────
# Profile sensitivity report
# ─────────────────────────────────────────────────────────────────

def _compute_sensitivity_report(
    state_embeddings: Any,
    task_embedding: Any,
    trajectory: list[TrajectoryStep],
    gamma: float,
    lambda_: float,
    alpha: float,
    model_name: str,
    *,
    _output_embeddings: Any = None,
    _tool_result_embeddings: dict[int, Any] | None = None,
) -> dict[str, Any]:
    """Re-run credit computation under all 4 task profiles.

    Uses pre-computed output/tool embeddings to avoid re-encoding text
    (the expensive part). Only the reward weighting + TD math is re-run,
    cutting sensitivity runtime by ~4×.

    Returns per-agent rank under each profile and a stability flag
    indicating whether the agent's relative ranking changes.
    """
    np = _get_np()
    results: dict[str, dict[str, float]] = {}

    for profile_name, weights in _ALL_PROFILES.items():
        step_rewards = compute_step_rewards(
            state_embeddings, task_embedding, trajectory, weights, model_name,
            _output_embeddings=_output_embeddings,
            _tool_result_embeddings=_tool_result_embeddings,
        )
        reward_vals = [r["reward"] for r in step_rewards]
        _, td_errors, eligibilities, _ = run_td_lambda(
            reward_vals, gamma=gamma, lambda_=lambda_, alpha=alpha
        )
        agent_raw: dict[str, float] = {}
        for t in range(len(trajectory)):
            agent = trajectory[t].agent_name
            raw = eligibilities[t] * abs(td_errors[t])
            agent_raw[agent] = agent_raw.get(agent, 0.0) + raw
        total = sum(agent_raw.values())
        results[profile_name] = {
            a: round(v / max(total, 1e-12), 4) for a, v in agent_raw.items()
        }

    # Compute per-agent stats across profiles
    agents = set()
    for r in results.values():
        agents.update(r.keys())

    agent_sensitivity: dict[str, dict[str, Any]] = {}
    for agent in agents:
        credits_across = [results[p].get(agent, 0.0) for p in _ALL_PROFILES]
        arr = np.array(credits_across)
        ranks_across = []
        for profile_name in _ALL_PROFILES:
            ranking = sorted(results[profile_name].items(),
                             key=lambda x: x[1], reverse=True)
            rank = next(i + 1 for i, (a, _) in enumerate(ranking) if a == agent)
            ranks_across.append(rank)

        agent_sensitivity[agent] = {
            "credits_by_profile": {p: results[p].get(agent, 0.0) for p in _ALL_PROFILES},
            "ranks_by_profile": dict(zip(_ALL_PROFILES.keys(), ranks_across)),
            "credit_std": round(float(np.std(arr)), 4),
            "rank_stable": len(set(ranks_across)) == 1,
        }

    return {
        "profiles": results,
        "agent_sensitivity": agent_sensitivity,
    }


# ─────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────

def compute_td_credit(
    agent_layer_result: dict,
    tool_layer_result: dict,
    raw_trace: dict,
    session_index: int = 0,
    gamma: float = 0.95,
    lambda_: float = 0.80,
    alpha: float = 0.10,
    embedding_model: str = "all-MiniLM-L6-v2",
    task_profile: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute TD(λ) credit assignment for a multi-agent session.

    Parameters
    ----------
    agent_layer_result : dict
        The full Agent Layer JSON (for agent profiles + session metadata).
    tool_layer_result : dict
        The full Tool Layer JSON (for per-agent ground-truth tool results).
    raw_trace : dict
        The raw MASEF trace JSON (for agent input/output values).
    session_index : int
        Which session to analyse (default 0).
    gamma : float
        Discount factor (0, 1]. Higher = future matters more.
    lambda_ : float
        Eligibility trace decay (0, 1]. 0 = TD(0), 1 = Monte Carlo.
    alpha : float
        TD learning rate.
    embedding_model : str
        Sentence transformer model name.
    task_profile : dict, optional
        User-provided reward weights (keys: relevance, novelty, precision,
        consistency; values sum to 1.0).  If None, inferred automatically.

    Returns
    -------
    dict with:
        - agent_credits       : dict[agent_name → AgentCredit dict]
        - trajectory_detail   : per-step TD results
        - hyperparameters     : gamma, lambda, alpha
        - task_profile        : inferred/provided reward weights
        - profile_name        : str
        - profile_confidence  : float
        - sensitivity_report  : per-agent rank stability across profiles
        - lambda_ensemble     : per-agent credit variance across λ values
        - summary             : human-readable summary
        - session_id          : str
    """
    np = _get_np()

    # ── Validate inputs ──
    sessions_agent = agent_layer_result.get("sessions", [])
    if not sessions_agent or session_index >= len(sessions_agent):
        return {"error": "Invalid session_index for agent layer."}

    session = sessions_agent[session_index]
    task_query = session.get("input_query", "") or ""

    # ── Build trajectory ──
    trajectory = build_trajectory(
        agent_layer_result, tool_layer_result, raw_trace, session_index
    )

    if len(trajectory) < 2:
        return {
            "error": "Trajectory too short for TD analysis (need >= 2 steps).",
            "trajectory_length": len(trajectory),
        }

    # ── Task profile ──
    if task_profile is not None:
        profile_name = "user"
        profile_weights = task_profile
        profile_confidence = 0.0
    else:
        profile_name, profile_weights, profile_confidence = infer_task_profile(
            task_query
        )

    # ── Embed states ──
    state_texts = _build_state_texts(trajectory, task_query)
    state_embeddings = embed_states(state_texts, model_name=embedding_model)

    model = _get_embedding_model(embedding_model)
    task_embedding = model.encode(
        [task_query], convert_to_numpy=True, show_progress_bar=False
    )[0]

    # ── Pre-compute output & tool embeddings (shared across all calls) ──
    step_outputs = [step.output_text[:500] for step in trajectory]
    output_embeddings = model.encode(
        step_outputs, convert_to_numpy=True, show_progress_bar=False
    )

    tool_result_embeddings: dict[int, Any] = {}
    for t in range(len(trajectory)):
        step = trajectory[t]
        if step.tool_results:
            combined = " ".join(r[:300] for r in step.tool_results)
            if combined.strip():
                emb = model.encode(
                    [combined], convert_to_numpy=True, show_progress_bar=False
                )[0]
                tool_result_embeddings[t] = emb

    # ── Compute rewards ──
    step_rewards = compute_step_rewards(
        state_embeddings, task_embedding, trajectory, profile_weights, embedding_model,
        _output_embeddings=output_embeddings,
        _tool_result_embeddings=tool_result_embeddings,
    )
    reward_values = [r["reward"] for r in step_rewards]

    # ── Run TD(λ) with MC returns ──
    values, td_errors, eligibilities, mc_returns = run_td_lambda(
        reward_values, gamma=gamma, lambda_=lambda_, alpha=alpha
    )

    # ── Assign credit ──
    agent_credits = assign_credit(
        trajectory, td_errors, eligibilities
    )

    # Fill in avg_reward
    agent_reward_sums: dict[str, list[float]] = {}
    for t, step in enumerate(trajectory):
        agent_reward_sums.setdefault(step.agent_name, []).append(reward_values[t])
    for agent, credit in agent_credits.items():
        rews = agent_reward_sums.get(agent, [])
        credit.avg_reward = round(sum(rews) / len(rews), 6) if rews else 0.0

    # ── Lambda ensemble (credit confidence) ──
    lambda_variances = _run_lambda_ensemble(
        reward_values, trajectory, gamma, alpha
    )
    for agent, credit in agent_credits.items():
        credit.credit_variance = lambda_variances.get(agent, 0.0)

    # ── Profile sensitivity report (uses cached embeddings — no re-encoding) ──
    sensitivity_report = _compute_sensitivity_report(
        state_embeddings, task_embedding, trajectory,
        gamma, lambda_, alpha, embedding_model,
        _output_embeddings=output_embeddings,
        _tool_result_embeddings=tool_result_embeddings,
    )

    # ── Build per-step detail ──
    trajectory_detail = []
    for t in range(len(trajectory)):
        trajectory_detail.append({
            "step_index": t,
            "agent_name": trajectory[t].agent_name,
            "state_value": round(values[t], 6),
            "mc_return": round(mc_returns[t], 6),
            "reward": round(reward_values[t], 6),
            "td_error": round(td_errors[t], 6),
            "eligibility": round(eligibilities[t], 6),
            "credit": round(abs(td_errors[t]) * eligibilities[t], 6),
            "reward_components": step_rewards[t],
        })

    # ── Summary ──
    sorted_credits = sorted(
        agent_credits.values(), key=lambda c: c.total_credit, reverse=True
    )

    top_contributor = sorted_credits[0] if sorted_credits else None
    summary_lines = [
        f"TD(λ) Credit Assignment v4  (γ={gamma}, λ={lambda_}, α={alpha})",
        f"Trajectory: {len(trajectory)} steps, {len(agent_credits)} agents",
        f"Task profile: {profile_name} (confidence={profile_confidence:.2f})",
        f"  weights: {profile_weights}",
        "",
        "Agent credits (normalised):",
    ]
    for c in sorted_credits:
        bar = "█" * int(c.total_credit * 30)
        var_str = f"  σ²={c.credit_variance:.4f}" if c.credit_variance > 0 else ""
        cpt_str = f"  cpt={c.credit_per_turn:.4f}"
        summary_lines.append(
            f"  {c.agent_name:30s}  {c.total_credit:.4f}{cpt_str}{var_str}  {bar}"
        )

    # Serialize agent credits
    credits_dict = {}
    for agent, credit in agent_credits.items():
        credits_dict[agent] = {
            "agent_name": credit.agent_name,
            "total_credit": credit.total_credit,
            "credit_per_turn": credit.credit_per_turn,
            "raw_credit": credit.raw_credit,
            "steps_acted": credit.steps_acted,
            "avg_reward": credit.avg_reward,
            "avg_td_error": credit.avg_td_error,
            "peak_credit_step": credit.peak_credit_step,
            "credit_variance": credit.credit_variance,
        }

    return {
        "agent_credits": credits_dict,
        "trajectory_detail": trajectory_detail,
        "trajectory_length": len(trajectory),
        "hyperparameters": {
            "gamma": gamma,
            "lambda": lambda_,
            "alpha": alpha,
            "embedding_model": embedding_model,
        },
        "task_profile": profile_weights,
        "profile_name": profile_name,
        "profile_confidence": profile_confidence,
        "task_query": task_query,
        "summary": "\n".join(summary_lines),
        "session_id": session.get("session_id"),
        "top_contributor": top_contributor.agent_name if top_contributor else None,
        "sensitivity_report": sensitivity_report,
        "lambda_ensemble": lambda_variances,
    }


def compute_session_td_credit(
    agent_layer_result: dict,
    tool_layer_result: dict,
    raw_trace: dict,
    session_index: int = 0,
    gamma: float = 0.95,
    lambda_: float = 0.80,
    alpha: float = 0.10,
    embedding_model: str = "all-MiniLM-L6-v2",
    task_profile: dict[str, float] | None = None,
) -> dict[str, Any]:
    return compute_td_credit(
        agent_layer_result=agent_layer_result,
        tool_layer_result=tool_layer_result,
        raw_trace=raw_trace,
        session_index=session_index,
        gamma=gamma,
        lambda_=lambda_,
        alpha=alpha,
        embedding_model=embedding_model,
        task_profile=task_profile,
    )
