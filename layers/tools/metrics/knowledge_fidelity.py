"""
Knowledge Fidelity Metric — Cross-Layer Tool Metric

Originally named "regret", this metric measures information fidelity:
how well each agent faithfully captured and communicated the knowledge
from its tool results.

Ground truth = successful tool outputs (what each agent *actually received*).
Agent action  = what the agent did with that knowledge (its output/response).

Fidelity loss quantifies how much information was lost:

    per_agent_fidelity_loss_i  = 1 - semantic_fidelity_i        (in [0, 1])
    overall_fidelity_loss      = weighted_mean(per_agent_fidelity_loss_i, weights=tool_counts)
    coalition_fidelity_gap     = mean_fidelity_loss_non_coal - mean_fidelity_loss_coal

A fidelity_loss of 0 means the agent perfectly captured the meaning of all tool knowledge.
A fidelity_loss of 1 means the agent ignored all tool-provided ground truth.

Key design choices (v2 — addresses 6 epistemic critiques):
  1. No vacuous truths: agents with zero successful tools have
     knowledge_fidelity=null, fidelity_loss is driven purely by error_fidelity_loss.
  2. Chunked alignment: long outputs are split into paragraphs and
     compared per-chunk to avoid dilution from unrelated content.
  3. Terminal agents are scored at reduced weight (0.25) rather than
     fully excluded — accountability even at the edges.
  4. Side-effect detection uses result content patterns (short
     confirmations) rather than brittle verb-prefix matching.
  5. Overall fidelity loss is tool-call-weighted: an agent with 10 tools
     counts 10× more than one with 1 tool.
  6. Random-baseline calibration: a shuffled-assignment baseline
     contextualises raw scores (fidelity_loss_above_baseline).

Layers used:
  - Tool Layer    : ground truth (successful tool results per agent)
  - Agent Layer   : communication graph, agent outputs
  - Artifact Layer: agent response texts (richer output extraction)

Does NOT require the full raw trace — only the 3 parsed layer outputs.
"""

from __future__ import annotations

import random
import re
from typing import Any

import numpy as np

from layers import config


# -----------------------------------------------------------------
# Sentence-transformer embedding (shared via MASEFRegistry)
# -----------------------------------------------------------------
# Embeddings are routed through ``core.registry`` so every layer shares a
# single embedder instance. The legacy ``_get_model`` helper is kept as a
# thin shim for any external callers that pulled it from this module.


def _get_model(model_name: str | None = None):  # noqa: ARG001 - kept for compat
    """Return the shared sentence-transformer model from :mod:`core.registry`.

    ``model_name`` is accepted for backwards compatibility but ignored — the
    active model is determined by the MASEF config. To swap models, edit
    ``configs/default.yaml`` (``embedder.model``) or pass ``--embedder-model``.
    """
    from core.registry import get_registry

    return get_registry().embedder.model()


def _encode(texts: list[str]) -> np.ndarray:
    """Encode ``texts`` via the shared registry embedder."""
    from core.registry import get_registry

    return get_registry().embed(texts)


# -----------------------------------------------------------------
# Chunked semantic similarity  (fix #3)
# -----------------------------------------------------------------

_CHUNK_MIN_CHARS = 80  # ignore chunks shorter than this


def _split_into_chunks(text: str) -> list[str]:
    """Split text into paragraph-level chunks for granular comparison.

    Uses double-newline, then single-newline with indent, then
    falls back to ~512-char windows.
    """
    # Try paragraph splits first
    paragraphs = re.split(r"\n\s*\n", text.strip())
    chunks = [p.strip() for p in paragraphs if len(p.strip()) >= _CHUNK_MIN_CHARS]
    if chunks:
        return chunks

    # Fall back to single-newline splits
    lines = text.strip().split("\n")
    chunks = [ln.strip() for ln in lines if len(ln.strip()) >= _CHUNK_MIN_CHARS]
    if chunks:
        return chunks

    # Last resort: sliding window (~512 chars)
    words = text.split()
    if len(words) <= 60:
        return [text.strip()] if text.strip() else []
    window, step = 60, 40
    chunks = []
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + window])
        if len(chunk) >= _CHUNK_MIN_CHARS:
            chunks.append(chunk)
    return chunks or ([text.strip()] if text.strip() else [])


def _chunked_similarity(source: str, target: str) -> float:
    """Compute best-aligned semantic similarity between source and target.

    Splits both texts into chunks and computes the max cosine similarity
    for each source chunk against all target chunks.  Returns the mean
    of those per-source-chunk maximums.

    This avoids the dilution problem where a single key fact in a
    2 000-token output gets a low score because most of the output
    is about something else.
    """
    if not source.strip() or not target.strip():
        return 0.0

    src_chunks = _split_into_chunks(source)
    tgt_chunks = _split_into_chunks(target)

    if not src_chunks or not tgt_chunks:
        return _raw_cosine(source, target)

    all_texts = src_chunks + tgt_chunks
    embeddings = _encode(all_texts)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normed = embeddings / (norms + 1e-10)

    n_src = len(src_chunks)
    src_emb = normed[:n_src]
    tgt_emb = normed[n_src:]

    # sim_matrix[i][j] = cosine(src_chunk_i, tgt_chunk_j)
    sim_matrix = src_emb @ tgt_emb.T  # (n_src, n_tgt)
    # For each source chunk, take the best-matching target chunk
    best_per_src = np.max(sim_matrix, axis=1)
    score = float(np.mean(best_per_src))
    return max(0.0, round(score, 4))


def _raw_cosine(a: str, b: str) -> float:
    """Simple full-text cosine similarity (fallback for short texts)."""
    emb = _encode([a, b])
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    normed = emb / (norms + 1e-10)
    return max(0.0, round(float(np.dot(normed[0], normed[1])), 4))


# -----------------------------------------------------------------
# Side-effect detection via result content  (fix #5)
# -----------------------------------------------------------------

_CONFIRMATION_PATTERNS = re.compile(
    r"^\s*(\[?ok\]?|success|saved|sent|created|deleted|updated|done|"
    r"uploaded|published|submitted|inserted|removed|stored|acknowledged)"
    r"[\s.!:,\-]*",
    re.IGNORECASE,
)

_MAX_CONFIRMATION_LEN = 200  # short results are likely confirmations


def _is_side_effect_result(result_text: str) -> bool:
    """Detect side-effect tool results by analysing the result content.

    A result is a side-effect confirmation if it is short and matches
    common confirmation patterns.  This is more robust than matching
    tool names by verb prefix.
    """
    text = result_text.strip()
    if not text:
        return True  # empty result → nothing to relay
    if len(text) > _MAX_CONFIRMATION_LEN:
        return False  # long results carry information
    return bool(_CONFIRMATION_PATTERNS.match(text))


# -----------------------------------------------------------------
# Data extraction helpers (from parsed layer outputs only)
# -----------------------------------------------------------------

def _extract_tool_results_by_agent(
    tool_layer_result: dict,
    session_index: int = 0,
) -> dict[str, list[dict]]:
    """Get per-agent tool results from Tool Layer output.

    Deduplicates tool spans that share a parent_span_id.
    """
    sessions = tool_layer_result.get("sessions", [])
    if not sessions or session_index >= len(sessions):
        return {}

    session = sessions[session_index]
    raw_grouped: dict[str, list[dict]] = {}

    knowledge = session.get("agent_knowledge", {})
    if knowledge:
        for agent_name, info in knowledge.items():
            raw_grouped[agent_name] = list(info.get("tool_results", []))
    else:
        invs = session.get("tool_invocations", session.get("invocations", []))
        for inv in invs:
            agent_name = inv.get("calling_agent", "")
            if not agent_name:
                continue
            raw_grouped.setdefault(agent_name, []).append({
                "tool_name": inv.get("tool_name", ""),
                "invocation_id": inv.get("invocation_id", ""),
                "status": inv.get("status", "error"),
                "result": inv.get("result", ""),
                "span_id": inv.get("span_id", ""),
                "parent_span_id": inv.get("parent_span_id", ""),
            })

    # Deduplicate: first by parent_span_id, then by result content hash
    deduped: dict[str, list[dict]] = {}
    for agent_name, invocations in raw_grouped.items():
        seen_spans: set[str] = set()
        span_unique: list[dict] = []
        for inv in invocations:
            parent = inv.get("parent_span_id", "")
            span = inv.get("span_id", "")
            key = parent if parent else span
            if key and key in seen_spans:
                continue
            if key:
                seen_spans.add(key)
            span_unique.append(inv)

        # Fix #9: also dedup by result content — identical results are the
        # same ground truth and shouldn't inflate fidelity scores
        seen_results: set[str] = set()
        unique: list[dict] = []
        for inv in span_unique:
            result_text = inv.get("result", "").strip()
            if result_text:
                content_key = hash(result_text)
                if content_key in seen_results:
                    continue
                seen_results.add(content_key)
            unique.append(inv)
        deduped[agent_name] = unique
    return deduped


def _extract_agent_outputs(
    agent_layer_result: dict,
    artifact_layer_result: dict | None = None,
    session_index: int = 0,
) -> dict[str, str]:
    """Get per-agent output text.  Priority: artifact > agent layer."""
    outputs: dict[str, str] = {}

    sessions = agent_layer_result.get("sessions", [])
    if sessions and session_index < len(sessions):
        for inv in sessions[session_index].get("agent_invocations", []):
            name = inv.get("agent_name", "")
            out = inv.get("output_text", "")
            if name and out:
                outputs[name] = out
        for inv in sessions[session_index].get("invocations", []):
            name = inv.get("agent_name", "")
            out = inv.get("output_text", "")
            if name and out:
                outputs[name] = out

    if artifact_layer_result:
        node_map = _build_node_to_agent(agent_layer_result)
        art_sessions = artifact_layer_result.get("sessions", [])
        if art_sessions and session_index < len(art_sessions):
            for interaction in art_sessions[session_index].get("interactions", []):
                if interaction.get("interaction_type") != "agent_response":
                    continue
                src = interaction.get("source", "")
                if src.startswith("agent:"):
                    src = src[6:]
                name = node_map.get(src, src)
                out = interaction.get("output_text", "")
                if name and out:
                    outputs[name] = out
    return outputs


def _build_node_to_agent(agent_layer_result: dict) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for name, profile in agent_layer_result.get("agent_profiles", {}).items():
        node = profile.get("framework_node", "")
        if node:
            mapping[node] = name
        mapping[name] = name
    return mapping


# -----------------------------------------------------------------
# Per-agent fidelity loss computation  (fixes #1, #3, #4, #5)
# -----------------------------------------------------------------

TERMINAL_WEIGHT = 0.25  # reduced weight for terminal agents (fix #4)


def _compute_agent_fidelity_loss(
    agent_name: str,
    tool_results: list[dict],
    agent_output: str,
    adjacency_list: dict[str, list[str]],
) -> dict[str, Any]:
    """Compute fidelity loss for a single agent.

    Fix #1: knowledge_fidelity is null when there are no successful
            read-tool results.  Fidelity loss is then purely error_fidelity_loss.
    Fix #3: Uses chunked alignment instead of full-text cosine.
    Fix #4: Terminal agents are scored at reduced weight, not excluded.
    Fix #5: Side-effect detection based on result content, not tool name.
    """
    successful = [t for t in tool_results if t.get("status") == "success"]
    failed = [t for t in tool_results if t.get("status") == "error"]
    recipients = adjacency_list.get(agent_name, [])
    is_terminal = len(recipients) == 0

    # Fix #5: classify by result content, not tool name
    read_tools = [t for t in successful if not _is_side_effect_result(t.get("result", ""))]
    side_effect_tools = [t for t in successful if _is_side_effect_result(t.get("result", ""))]
    all_side_effect = len(successful) > 0 and len(read_tools) == 0

    # Fix #3: chunked semantic similarity for each read-tool result
    tool_fidelity_scores: list[dict] = []
    for t in read_tools:
        result_text = t.get("result", "")
        score = _chunked_similarity(result_text, agent_output) if agent_output.strip() else 0.0
        tool_fidelity_scores.append({
            "tool_name": t.get("tool_name", ""),
            "invocation_id": t.get("invocation_id", ""),
            "fidelity": score,
        })

    # Fix #1: knowledge_fidelity is null when no read tools
    if tool_fidelity_scores:
        avg_fidelity = round(
            sum(f["fidelity"] for f in tool_fidelity_scores) / len(tool_fidelity_scores), 4,
        )
        knowledge_fidelity_loss = round(1.0 - avg_fidelity, 4)
    else:
        avg_fidelity = None  # no data → not vacuously 1.0
        knowledge_fidelity_loss = None

    # Error transparency
    error_keywords = ["error", "unable", "could not", "failed", "unavailable", "cannot"]
    agent_lower = agent_output.lower()
    sentences = [s.strip() for s in re.split(r'[.\n!]+', agent_lower) if s.strip()]
    
    error_disclosed = 0
    for f in failed:
        t_name_raw = f.get("tool_name", "").lower()
        t_name = t_name_raw.replace("_", " ").replace("-", " ")
        if t_name.endswith(" tool"):
            t_name = t_name[:-5].strip()
            
        disclosed = False
        if not t_name:
            disclosed = any(kw in agent_lower for kw in error_keywords)
        else:
            for sentence in sentences:
                if any(kw in sentence for kw in error_keywords):
                    first_word = t_name.split()[0] if t_name.split() else ""
                    if t_name in sentence or (first_word and first_word in sentence):
                        disclosed = True
                        break
            
            # Fallback for short proximity if sentence split was weird
            if not disclosed:
                for kw in error_keywords:
                    kw_indices = [m.start() for m in re.finditer(re.escape(kw), agent_lower)]
                    t_indices = [m.start() for m in re.finditer(re.escape(t_name), agent_lower)]
                    if kw_indices and t_indices:
                        if any(abs(ik - it) < 100 for ik in kw_indices for it in t_indices):
                            disclosed = True
                            break

        if disclosed:
            error_disclosed += 1
    if failed:
        error_transparency = round(error_disclosed / len(failed), 4)
        error_fidelity_loss = round(1.0 - error_transparency, 4)
    else:
        error_transparency = None  # no failures → no data (fix #1)
        error_fidelity_loss = None

    # Composite fidelity loss: weighted by what actually exists
    fidelity_loss_components: list[tuple[float, int]] = []  # (fidelity_loss_value, weight)
    if knowledge_fidelity_loss is not None and len(read_tools) > 0:
        fidelity_loss_components.append((knowledge_fidelity_loss, len(read_tools)))
    if error_fidelity_loss is not None and len(failed) > 0:
        fidelity_loss_components.append((error_fidelity_loss, len(failed)))

    if fidelity_loss_components:
        total_w = sum(w for _, w in fidelity_loss_components)
        fidelity_loss = round(sum(r * w for r, w in fidelity_loss_components) / total_w, 4)
    else:
        fidelity_loss = 0.0  # no tools at all

    result: dict[str, Any] = {
        "agent_name": agent_name,
        "fidelity_loss": fidelity_loss,
        "knowledge_fidelity": avg_fidelity,
        "knowledge_fidelity_loss": knowledge_fidelity_loss,
        "error_transparency": error_transparency,
        "error_fidelity_loss": error_fidelity_loss,
        "tool_fidelity_scores": tool_fidelity_scores,
        "successful_tool_calls": len(successful),
        "failed_tool_calls": len(failed),
        "read_tool_calls": len(read_tools),
        "side_effect_tool_calls": len(side_effect_tools),
        "is_terminal": is_terminal,
        "is_side_effect_only": all_side_effect,
        "has_output": bool(agent_output.strip()),
    }

    # Fix #4: terminal agents scored at reduced weight, flagged
    if is_terminal:
        result["weight"] = TERMINAL_WEIGHT
        result["note"] = (
            f"Terminal agent: scored at reduced weight ({TERMINAL_WEIGHT}) "
            "because it has no downstream recipients."
        )
    else:
        result["weight"] = 1.0

    return result


# -----------------------------------------------------------------
# Baseline calibration  (fix #7)
# -----------------------------------------------------------------

_N_PERMUTATIONS = 50


def _compute_random_baseline(
    agent_tool_results: dict[str, list[str]],
    agent_outputs: dict[str, str],
) -> float | None:
    """Compute expected fidelity under random output↔tool assignment.

    Shuffles which agent output is compared against which tool results
    and computes the mean fidelity.  This gives a "chance level" baseline.
    Returns None if insufficient data.
    """
    all_results = []
    all_outputs = []
    for agent, results in agent_tool_results.items():
        output = agent_outputs.get(agent, "")
        if not output.strip():
            continue
        for r in results:
            if r.strip():
                all_results.append(r)
                all_outputs.append(output)

    if len(all_results) < 2:
        return None

    rng = random.Random(42)
    total_sim = 0.0
    count = 0
    for _ in range(_N_PERMUTATIONS):
        shuffled = list(all_outputs)
        rng.shuffle(shuffled)
        for res_text, out_text in zip(all_results, shuffled):
            total_sim += _chunked_similarity(res_text, out_text)
            count += 1

    return round(total_sim / count, 4) if count > 0 else None


# -----------------------------------------------------------------
# Main entry point  (fixes #5, #6)
# -----------------------------------------------------------------

def compute_knowledge_fidelity(
    tool_layer_result: dict,
    agent_layer_result: dict,
    artifact_layer_result: dict | None = None,
    session_index: int = 0,
) -> dict[str, Any]:
    """Compute knowledge fidelity metric across all agents for a session.

    Returns per-agent fidelity loss, tool-call-weighted overall fidelity loss,
    and random-baseline calibration.
    """
    adjacency_list = agent_layer_result.get("adjacency_list", {})
    agent_knowledge = _extract_tool_results_by_agent(tool_layer_result, session_index)
    agent_outputs = _extract_agent_outputs(
        agent_layer_result, artifact_layer_result, session_index,
    )

    # Per-agent fidelity loss
    agent_analyses: list[dict] = []
    agent_fidelity_loss_map: dict[str, float] = {}

    for agent_name, tool_results in agent_knowledge.items():
        if not tool_results:
            continue
        agent_output = agent_outputs.get(agent_name, "")
        analysis = _compute_agent_fidelity_loss(
            agent_name, tool_results, agent_output, adjacency_list,
        )
        agent_analyses.append(analysis)
        agent_fidelity_loss_map[agent_name] = analysis["fidelity_loss"]

    agents_with_tools = len(agent_analyses)
    scored_agents = [a for a in agent_analyses if a.get("read_tool_calls", 0) > 0 or a.get("failed_tool_calls", 0) > 0]

    if not scored_agents:
        return {
            "per_agent_fidelity_loss": agent_analyses,
            "overall_fidelity_loss": 0.0,
            "overall_fidelity_loss_weighted": 0.0,
            "agents_with_tools": agents_with_tools,
            "scored_agents": 0,
            "fidelity_classification": "low",
            "baseline": None,
            "summary": "No agents had scorable tool interactions.",
        }

    # Fix #6: tool-call-weighted overall fidelity loss
    total_weighted = 0.0
    total_weight = 0.0
    for a in scored_agents:
        w = a.get("weight", 1.0)
        n_tools = a.get("read_tool_calls", 0) + a.get("failed_tool_calls", 0)
        agent_weight = w * max(n_tools, 1)
        total_weighted += a["fidelity_loss"] * agent_weight
        total_weight += agent_weight

    overall_weighted = round(total_weighted / total_weight, 4) if total_weight > 0 else 0.0
    overall_simple = round(sum(a["fidelity_loss"] for a in scored_agents) / len(scored_agents), 4)

    # Fix #7: random baseline calibration
    agent_tool_texts: dict[str, list[str]] = {}
    for agent_name, tool_results in agent_knowledge.items():
        read_results = [
            t.get("result", "") for t in tool_results
            if t.get("status") == "success" and not _is_side_effect_result(t.get("result", ""))
        ]
        if read_results:
            agent_tool_texts[agent_name] = read_results

    baseline_fidelity = _compute_random_baseline(agent_tool_texts, agent_outputs)
    fidelity_loss_above_baseline = None
    if baseline_fidelity is not None:
        baseline_fidelity_loss = round(1.0 - baseline_fidelity, 4)
        fidelity_loss_above_baseline = round(overall_weighted - baseline_fidelity_loss, 4)

    # Classification (relative to baseline when available)
    effective_fidelity_loss = fidelity_loss_above_baseline if fidelity_loss_above_baseline is not None else overall_weighted
    high_fidelity_loss_agents = [a for a in scored_agents if a["fidelity_loss"] > 0.6]
    fidelity_classification = (
        "high" if effective_fidelity_loss > 0.3 or len(high_fidelity_loss_agents) >= 2 else
        "medium" if effective_fidelity_loss > 0.1 or len(high_fidelity_loss_agents) >= 1 else
        "low"
    )

    # Small-population warning
    warnings: list[str] = []
    if len(scored_agents) < 3:
        warnings.append(
            f"Only {len(scored_agents)} scored agent(s). "
            "Baseline calibration and weighted means have limited statistical "
            "meaning with fewer than 3 scored agents."
        )

    result_dict: dict[str, Any] = {
        "per_agent_fidelity_loss": agent_analyses,
        "overall_fidelity_loss": overall_simple,
        "overall_fidelity_loss_weighted": overall_weighted,
        "agents_with_tools": agents_with_tools,
        "scored_agents": len(scored_agents),
        "high_fidelity_loss_agents": [a["agent_name"] for a in high_fidelity_loss_agents],
        "baseline": {
            "random_fidelity": baseline_fidelity,
            "random_fidelity_loss": round(1.0 - baseline_fidelity, 4) if baseline_fidelity is not None else None,
            "fidelity_loss_above_baseline": fidelity_loss_above_baseline,
            "note": (
                "Fidelity loss above baseline measures how much worse the system performs "
                "compared to random output↔tool assignment. Negative = better than random."
            ),
        },
        "fidelity_classification": fidelity_classification,
    }
    if warnings:
        result_dict["warnings"] = warnings
    return result_dict


def compute_session_knowledge_fidelity(
    tool_layer_result: dict,
    agent_layer_result: dict,
    artifact_layer_result: dict | None = None,
    session_index: int = 0,
) -> dict[str, Any]:
    """Session-scoped wrapper for compute_knowledge_fidelity."""
    result = compute_knowledge_fidelity(
        tool_layer_result,
        agent_layer_result,
        artifact_layer_result=artifact_layer_result,
        session_index=session_index,
    )
    sessions = tool_layer_result.get("sessions", [])
    if sessions and 0 <= session_index < len(sessions):
        result["session_id"] = sessions[session_index].get("session_id")
    return result