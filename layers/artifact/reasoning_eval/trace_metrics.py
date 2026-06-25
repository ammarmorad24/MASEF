"""
Trace-Direct Metrics (Tier 1)
==============================
Metrics computed directly on artifact_layer_traces.json without
claim extraction or NLI. Pure embedding + pattern-matching operations.

All scores are in [0, 1]. Higher is better except where noted.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Dict, List, Optional

import numpy as np


# ---------------------------------------------------------------------------
#  Tool success rate
# ---------------------------------------------------------------------------

_FAILURE_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r'\bmock\b',
        r'\b(?:could not|cannot|unable to)\b',
        r'\b(?:error|exception|traceback)\b',
        r'\bfailed\b',
        r'\btimeout\b',
        r'\b(?:not found|404|500)\b',
        r'\bno results?\b',
        r'\binvalid\b.*\b(?:response|input|key|token)\b',
    ]
]


def tool_success_rate(interactions: List[dict]) -> Dict[str, Any]:
    """Compute tool success/failure rate from trace interactions.

    Returns:
        {
            "score": float in [0, 1] (1 = all tools succeeded),
            "total": int,
            "succeeded": int,
            "failed": int,
            "per_tool": {tool_name: {total, succeeded, failed, rate}}
        }
    """
    per_tool: Dict[str, Dict[str, int]] = {}
    total = 0
    failed = 0

    for ix in interactions:
        if ix.get("interaction_type") != "tool_call":
            continue

        source = ix.get("source", "")
        tool_name = source.split(":", 1)[1] if ":" in source else source
        output = (ix.get("output_text", "") or "").strip()

        total += 1
        is_failure = any(p.search(output) for p in _FAILURE_PATTERNS)

        if tool_name not in per_tool:
            per_tool[tool_name] = {"total": 0, "succeeded": 0, "failed": 0}

        per_tool[tool_name]["total"] += 1
        if is_failure:
            per_tool[tool_name]["failed"] += 1
            failed += 1
        else:
            per_tool[tool_name]["succeeded"] += 1

    for t in per_tool.values():
        t["rate"] = t["succeeded"] / t["total"] if t["total"] > 0 else 1.0

    succeeded = total - failed
    score = succeeded / total if total > 0 else 1.0

    return {
        "score": score,
        "total": total,
        "succeeded": succeeded,
        "failed": failed,
        "per_tool": per_tool,
    }


# ---------------------------------------------------------------------------
#  Claim diversity (per-agent)
# ---------------------------------------------------------------------------

def claim_diversity(embeddings: np.ndarray) -> float:
    """Mean pairwise dissimilarity: 1 - mean(off-diagonal cosine).

    1.0 = all claims are completely different.
    0.0 = all claims are identical.
    """
    n = len(embeddings)
    if n < 2:
        return 1.0

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-10
    emb_n = embeddings / norms
    sim = emb_n @ emb_n.T
    mask = ~np.eye(n, dtype=bool)
    mean_sim = sim[mask].mean()
    return float(max(0.0, min(1.0, 1.0 - mean_sim)))


# ---------------------------------------------------------------------------
#  Cross-agent similarity matrix
# ---------------------------------------------------------------------------

def cross_agent_similarity(
    agent_embeddings: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """NxN mean cosine similarity between each agent pair's outputs.

    Detects echo chambers (high cross-agent similarity = agents copying each other).

    Returns:
        {
            "matrix": {agent_a|agent_b: similarity},
            "echo_chamber_score": float (1 - mean of all cross-agent similarities),
        }
    """
    agents = sorted(agent_embeddings.keys())
    matrix: Dict[str, float] = {}
    all_sims = []

    for i, a1 in enumerate(agents):
        for a2 in agents[i + 1:]:
            emb1 = agent_embeddings[a1]
            emb2 = agent_embeddings[a2]
            if len(emb1) == 0 or len(emb2) == 0:
                matrix[f"{a1}|{a2}"] = 0.0
                continue

            n1 = emb1 / (np.linalg.norm(emb1, axis=1, keepdims=True) + 1e-10)
            n2 = emb2 / (np.linalg.norm(emb2, axis=1, keepdims=True) + 1e-10)
            sim = n1 @ n2.T
            mean_sim = float(sim.mean())
            matrix[f"{a1}|{a2}"] = round(mean_sim, 4)
            all_sims.append(mean_sim)

    echo_score = 1.0 - float(np.mean(all_sims)) if all_sims else 1.0

    return {
        "matrix": matrix,
        "echo_chamber_score": round(max(0.0, min(1.0, echo_score)), 4),
    }


# ---------------------------------------------------------------------------
#  Information flow score
# ---------------------------------------------------------------------------

def information_flow_score(
    agent_embeddings: Dict[str, np.ndarray],
    agent_order: List[str],
) -> Dict[str, Any]:
    """Measure how much each agent builds on prior agents' outputs.

    For each agent (except the first), compute max cosine similarity
    to any prior agent's output embeddings. High = building on prior work.

    Returns:
        {
            "score": float in [0, 1],
            "per_agent": {agent: max_similarity_to_prior}
        }
    """
    if len(agent_order) < 2:
        return {"score": 1.0, "per_agent": {}}

    per_agent = {}
    scores = []

    for i, agent in enumerate(agent_order):
        if i == 0:
            continue

        current_emb = agent_embeddings.get(agent)
        if current_emb is None or len(current_emb) == 0:
            per_agent[agent] = 0.0
            scores.append(0.0)
            continue

        prior_embs = []
        for prior_agent in agent_order[:i]:
            e = agent_embeddings.get(prior_agent)
            if e is not None and len(e) > 0:
                prior_embs.append(e)

        if not prior_embs:
            per_agent[agent] = 0.0
            scores.append(0.0)
            continue

        all_prior = np.vstack(prior_embs)
        n_cur = current_emb / (np.linalg.norm(current_emb, axis=1, keepdims=True) + 1e-10)
        n_prior = all_prior / (np.linalg.norm(all_prior, axis=1, keepdims=True) + 1e-10)
        sim = n_cur @ n_prior.T
        max_sim = float(sim.max(axis=1).mean())
        per_agent[agent] = round(min(1.0, max(0.0, max_sim)), 4)
        scores.append(min(1.0, max(0.0, max_sim)))

    return {
        "score": round(float(np.mean(scores)), 4) if scores else 1.0,
        "per_agent": per_agent,
    }


# ---------------------------------------------------------------------------
#  Thinking-to-output ratio
# ---------------------------------------------------------------------------

def thinking_output_ratio(interactions: List[dict]) -> Dict[str, Any]:
    """Per-agent ratio of thinking text length to output text length.

    High = deep reasoning before output. Low/zero = shallow pass-through.
    """
    agent_thinking: Dict[str, int] = {}
    agent_output: Dict[str, int] = {}

    for ix in interactions:
        if ix.get("interaction_type") != "agent_response":
            continue

        source = ix.get("source", "")
        if not source.startswith("agent:"):
            continue
        agent = source.split(":", 1)[1]

        thinking = len((ix.get("thinking_text", "") or "").strip())
        output = len((ix.get("output_text", "") or "").strip())

        agent_thinking[agent] = agent_thinking.get(agent, 0) + thinking
        agent_output[agent] = agent_output.get(agent, 0) + output

    per_agent = {}
    ratios = []
    for agent in agent_thinking:
        t = agent_thinking[agent]
        o = agent_output.get(agent, 0)
        ratio = t / o if o > 0 else 0.0
        capped = min(ratio, 5.0) / 5.0
        per_agent[agent] = {
            "thinking_chars": t,
            "output_chars": o,
            "raw_ratio": round(ratio, 4),
            "score": round(capped, 4),
        }
        ratios.append(capped)

    return {
        "score": round(float(np.mean(ratios)), 4) if ratios else 0.0,
        "per_agent": per_agent,
    }


# ---------------------------------------------------------------------------
#  Tool opportunity score
# ---------------------------------------------------------------------------

_TOOL_SIM_THRESHOLD = 0.35


def tool_opportunity_score(
    interactions: List[dict],
    embed_fn: Callable,
) -> Dict[str, Any]:
    """Detect potential missed tool opportunities via embedding similarity.

    For each agent_response with thinking_text that is NOT followed by a
    tool_call, compute max cosine similarity between the thinking text and
    all available tool descriptions. High similarity = agent was reasoning
    about a tool-like task but didn't invoke one.

    Returns:
        {
            "score": float in [0, 1] (1 = no missed opportunities),
            "total_thinking_steps": int,
            "missed_opportunities": [{agent, step, max_similarity, closest_tool}],
            "per_agent": {agent: {missed_count, avg_similarity, max_similarity}},
        }
    """
    tool_descriptions: Dict[str, str] = {}
    for ix in interactions:
        for tool in ix.get("context_tools", []):
            if isinstance(tool, dict):
                name = tool.get("name", "")
                desc = tool.get("description", "")
                if name and desc:
                    tool_descriptions[name] = desc

    if not tool_descriptions:
        return {"score": 1.0, "total_thinking_steps": 0, "missed_opportunities": [], "per_agent": {}}

    indexed = list(enumerate(interactions))

    thinking_steps = []
    for i, ix in indexed:
        if ix.get("interaction_type") != "agent_response":
            continue
        source = ix.get("source", "")
        if not source.startswith("agent:"):
            continue
        thinking = (ix.get("thinking_text", "") or "").strip()
        if not thinking:
            continue
        agent = source.split(":", 1)[1]

        has_tool_after = False
        for j in range(i + 1, min(i + 6, len(interactions))):
            nxt = interactions[j]
            if nxt.get("interaction_type") == "tool_call":
                has_tool_after = True
                break
            if nxt.get("interaction_type") == "agent_response":
                break

        thinking_steps.append({
            "agent": agent,
            "step": ix.get("step", 0),
            "thinking": thinking,
            "had_tool": has_tool_after,
        })

    missed = [ts for ts in thinking_steps if not ts["had_tool"]]

    if not missed:
        return {
            "score": 1.0,
            "total_thinking_steps": len(thinking_steps),
            "missed_opportunities": [],
            "per_agent": {},
        }

    tool_texts = list(tool_descriptions.values())
    tool_names = list(tool_descriptions.keys())
    tool_embs = embed_fn(tool_texts)
    tool_norm = tool_embs / (np.linalg.norm(tool_embs, axis=1, keepdims=True) + 1e-10)

    per_agent_sims: Dict[str, List[float]] = {}
    opportunity_details = []

    for m in missed:
        t_emb = embed_fn([m["thinking"][:1000]])
        t_norm = t_emb / (np.linalg.norm(t_emb, axis=1, keepdims=True) + 1e-10)
        sim = t_norm @ tool_norm.T
        max_sim = float(sim.max())
        best_idx = int(sim.argmax())

        agent = m["agent"]
        per_agent_sims.setdefault(agent, []).append(max_sim)

        if max_sim > _TOOL_SIM_THRESHOLD:
            opportunity_details.append({
                "agent": agent,
                "step": m["step"],
                "max_similarity": round(max_sim, 4),
                "closest_tool": tool_names[best_idx],
            })

    flagged = len(opportunity_details)
    score = 1.0 - (flagged / len(thinking_steps)) if thinking_steps else 1.0

    per_agent = {}
    for agent, sims in per_agent_sims.items():
        per_agent[agent] = {
            "missed_count": sum(1 for s in sims if s > _TOOL_SIM_THRESHOLD),
            "avg_similarity": round(float(np.mean(sims)), 4),
            "max_similarity": round(float(np.max(sims)), 4),
        }

    return {
        "score": round(max(0.0, min(1.0, score)), 4),
        "total_thinking_steps": len(thinking_steps),
        "missed_opportunities": opportunity_details,
        "per_agent": per_agent,
    }


# ---------------------------------------------------------------------------
#  LLM-based tool opportunity analysis (separate from embedding-based)
# ---------------------------------------------------------------------------

def _load_tool_opp_prompt() -> str:
    prompt_path = os.path.join(os.path.dirname(__file__), "tool_opp_prompt.txt")
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()


def tool_opportunity_llm_analysis(
    embedding_result: Dict[str, Any],
    llm,
    chunk_size: int = 20,
    max_retries: int = 3,
) -> Dict[str, Any]:
    """Refine embedding-based missed opportunities with LLM judgment.

    Takes the missed_opportunities list from tool_opportunity_score() and
    asks the LLM to confirm which are genuine missed tool calls.

    Returns updated result dict with llm_confirmed_opportunities added.
    """
    import time

    candidates = embedding_result.get("missed_opportunities", [])
    if not candidates:
        return {**embedding_result, "llm_confirmed_opportunities": [], "llm_analysis": True}

    prompt = _load_tool_opp_prompt()
    confirmed = []

    for i in range(0, len(candidates), chunk_size):
        chunk = candidates[i:i + chunk_size]
        payload = json.dumps(chunk, ensure_ascii=False)

        for attempt in range(max_retries):
            try:
                response = llm.invoke([
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": payload},
                ])
                raw = response.content if hasattr(response, "content") else response
                if isinstance(raw, list):
                    raw = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in raw)
                elif not isinstance(raw, str):
                    raw = str(raw)

                bracket_start = raw.find("[")
                bracket_end = raw.rfind("]")
                if bracket_start != -1 and bracket_end > bracket_start:
                    parsed = json.loads(raw[bracket_start:bracket_end + 1])
                    confirmed.extend([r for r in parsed if r.get("missed") is True])
                break
            except Exception as e:
                err = str(e).lower()
                is_transient = any(k in err for k in ["429", "rate", "queue", "too many", "504", "timeout"])
                if attempt < max_retries - 1 and is_transient:
                    wait = 10 * (2 ** attempt)
                    print(f"      [WARN] tool_opp LLM retry in {wait}s (attempt {attempt+1}/{max_retries})...")
                    time.sleep(wait)
                else:
                    print(f"      [WARN] tool_opp LLM failed: {e}")
                    break

        if i + chunk_size < len(candidates):
            time.sleep(4)  # respect 15 RPM

    flagged = len(confirmed)
    total = embedding_result.get("total_thinking_steps", 1)
    score = 1.0 - (flagged / total) if total > 0 else 1.0

    return {
        **embedding_result,
        "score": round(max(0.0, min(1.0, score)), 4),
        "llm_confirmed_opportunities": confirmed,
        "llm_analysis": True,
    }


# ---------------------------------------------------------------------------
#  Orchestrator
# ---------------------------------------------------------------------------

def compute_trace_metrics(
    traces_data: dict,
    scorer=None,
    agent_claims: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Any]:
    """Run all Tier 1 metrics on trace data.

    Args:
        traces_data: Loaded artifact_layer_traces.json.
        scorer: FactScorer instance (for embeddings).
        agent_claims: Pre-extracted per-agent claims (from trace_claims).
            If not provided, extracts from traces.

    Returns:
        Dict of all Tier 1 metric results.
    """
    sessions = traces_data.get("sessions", [])
    all_interactions = []
    for session in sessions:
        all_interactions.extend(session.get("interactions", []))

    # Tool success rate (no embeddings needed)
    tsr = tool_success_rate(all_interactions)

    # Thinking/output ratio (no embeddings needed)
    tor = thinking_output_ratio(all_interactions)

    # Build embed function for embedding-based metrics.
    # Routes through the shared MASEFRegistry so we reuse a single embedder
    # instance across the whole pipeline.
    _cached_mm = None

    def embed_fn(texts):
        nonlocal _cached_mm
        if scorer is not None:
            return scorer._embed_sentences(texts)
        if _cached_mm is None:
            from layers.artifact.processing.models import ModelManager
            _cached_mm = ModelManager()
        return _cached_mm.get_sentence_model().encode(texts, convert_to_numpy=True, show_progress_bar=False)

    # Embedding-based metrics require agent claims
    agent_emb: Dict[str, np.ndarray] = {}
    per_agent_diversity: Dict[str, float] = {}
    agent_order: List[str] = []

    if agent_claims and scorer is not None:
        for agent, claims in agent_claims.items():
            if claims:
                agent_order.append(agent)
                emb = scorer._embed_sentences(claims)
                agent_emb[agent] = emb
                per_agent_diversity[agent] = round(claim_diversity(emb), 4)
            else:
                agent_emb[agent] = np.array([]).reshape(0, 0)
                per_agent_diversity[agent] = 1.0
    else:
        from layers.artifact.processing.trace_claims import _parse_interactions
        agent_sents, _, _, _, agent_order = _parse_interactions(traces_data)
        if scorer is not None:
            for agent, sents in agent_sents.items():
                if sents:
                    emb = scorer._embed_sentences(sents)
                    agent_emb[agent] = emb
                    per_agent_diversity[agent] = round(claim_diversity(emb), 4)

    cas = cross_agent_similarity(agent_emb) if agent_emb else {"matrix": {}, "echo_chamber_score": 1.0}
    ifs = information_flow_score(agent_emb, agent_order) if agent_emb else {"score": 1.0, "per_agent": {}}

    avg_diversity = float(np.mean(list(per_agent_diversity.values()))) if per_agent_diversity else 1.0

    # Tool opportunity (embedding-based)
    tos = tool_opportunity_score(all_interactions, embed_fn)

    return {
        "tool_success_rate": tsr,
        "claim_diversity": {
            "score": round(avg_diversity, 4),
            "per_agent": per_agent_diversity,
        },
        "cross_agent_similarity": cas,
        "information_flow": ifs,
        "thinking_output_ratio": tor,
        "tool_opportunity": tos,
    }