"""
MAS ROSCOE — Multi-Agent System extensions for ROSCOE scoring.
===============================================================
Two-level evaluation architecture:

  INTRA-AGENT (per agent):
    ├─ Agents WITH tools  → Consistency (agent↔tool), Compliance, Feasibility, GraphCoherence
    └─ Agents WITHOUT tools → Consistency (agent↔upstream), Compliance, GraphCoherence

  INTER-AGENT (across MAS):
    └─ InterAgentCoherence — cross-agent contradiction rate via FAISS+NLI

FAISS pre-filtering replaces O(N²) Cartesian NLI with O(N log N) ANN search.
"""

from __future__ import annotations

import numpy as np
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from itertools import combinations

from layers.artifact.roscoe.base import FactChain, _embedding_alignment
from layers.artifact.roscoe.faiss_filter import (
    get_candidate_pairs,
    filter_cross_agent_pairs,
    DEFAULT_TAU,
)
from layers.artifact.roscoe.reasoning_graph import reasoning_graph_score

# ---------------------------------------------------------------------------
#  Score quality flags
# ---------------------------------------------------------------------------

def _flag(score: float) -> str:
    """Return a quality label for a score in [0, 1]."""
    if score >= 0.85:
        return "excellent"
    if score >= 0.70:
        return "good"
    if score >= 0.50:
        return "moderate"
    if score >= 0.30:
        return "warning"
    return "critical"


# ---------------------------------------------------------------------------
#  Data structures
# ---------------------------------------------------------------------------

@dataclass
class AgentFactChain:
    """Facts attributed to a single agent, paired with their grounding context."""
    agent_name: str
    agent_facts: List[str]
    tool_facts: List[str]
    system_facts: List[str]
    fact_chain: FactChain = None
    context_chain: FactChain = None
    system_chain: FactChain = None
    step_order: int = 0
    has_tools: bool = False  # True if this agent called tools directly


def _extract_name(source: str, source_type: str) -> str:
    if source_type and ":" in source_type:
        return source_type.split(":", 1)[1]
    if source and ":" in source:
        return source.split(":", 1)[1]
    return source


# ---------------------------------------------------------------------------
#  Build agent fact chains
# ---------------------------------------------------------------------------

def build_agent_fact_chains(
    fact_table: Dict[str, Any],
) -> List[AgentFactChain]:
    agent_facts_map = defaultdict(list)
    agent_steps = {}

    for fact in fact_table.get("agent_facts", []):
        name = _extract_name(fact.get("source", ""), fact.get("source_type", ""))
        claim = fact.get("claim", "")
        if name and claim:
            agent_facts_map[name].append(claim)
            step = fact.get("step", fact.get("fact_id", 0))
            if name not in agent_steps or step < agent_steps[name]:
                agent_steps[name] = step

    # STRICT 1-TO-1 MAPPING: tool facts by calling agent
    tool_facts_map = defaultdict(list)
    for fact in fact_table.get("tool_facts", []):
        caller = fact.get("agent")
        if not caller:
            caller = _extract_name(fact.get("source", ""), fact.get("source_type", ""))
        claim = fact.get("claim", "")
        if caller and claim:
            tool_facts_map[caller].append(claim)

    # System facts
    system_facts_map = defaultdict(list)
    for fact in fact_table.get("system_facts", []):
        name = _extract_name(fact.get("source", ""), fact.get("source_type", ""))
        claim = fact.get("claim", "")
        if name and claim:
            system_facts_map[name].append(claim)

    chains = []
    global_system = system_facts_map.get("global", [])
    sorted_agents = sorted(agent_facts_map.keys(), key=lambda a: agent_steps.get(a, 0))
    cumulative_upstream_facts = []

    for agent_name in sorted_agents:
        agent_system = list(set(system_facts_map.get(agent_name, []) + global_system))
        agent_specific_tools = tool_facts_map.get(agent_name, [])
        has_tools = bool(agent_specific_tools)

        if agent_specific_tools:
            context_claims = agent_specific_tools
        elif cumulative_upstream_facts:
            context_claims = cumulative_upstream_facts.copy()
        else:
            context_claims = [""]

        chains.append(AgentFactChain(
            agent_name=agent_name,
            agent_facts=agent_facts_map[agent_name],
            tool_facts=context_claims,
            system_facts=agent_system,
            fact_chain=FactChain(agent_facts_map[agent_name]),
            context_chain=FactChain(context_claims),
            system_chain=FactChain(agent_system if agent_system else [""]),
            step_order=agent_steps.get(agent_name, 0),
            has_tools=has_tools,
        ))

        cumulative_upstream_facts.extend(agent_facts_map[agent_name])

    return chains


# ---------------------------------------------------------------------------
#  FAISS-accelerated contradiction
# ---------------------------------------------------------------------------

def _faiss_filtered_contradiction(
    scorer: Any,
    context_strs: List[str],
    hypo_strs: List[str],
    tau: float = DEFAULT_TAU,
) -> np.ndarray:
    """Compute max contradiction per hypothesis using FAISS pre-filtering.

    Falls back to Cartesian product if the number of pairs is small (<100).
    """
    n_ctx, n_hyp = len(context_strs), len(hypo_strs)
    if n_ctx * n_hyp == 0:
        return np.zeros(max(n_hyp, 1))

    # For small pair counts, Cartesian is faster than FAISS overhead
    if n_ctx * n_hyp < 100:
        return scorer._max_contradiction(context_strs, hypo_strs)

    # Embed both sets
    ctx_emb = scorer._embed_sentences(context_strs)
    hyp_emb = scorer._embed_sentences(hypo_strs)

    # Combine into single embedding matrix for FAISS
    all_emb = np.vstack([ctx_emb, hyp_emb]).astype(np.float32)
    all_strs = context_strs + hypo_strs

    # Get candidate pairs above tau
    pairs = get_candidate_pairs(all_emb, tau=tau)

    # Filter: keep only pairs where one is context and one is hypothesis
    ctx_set = set(range(n_ctx))
    hyp_set = set(range(n_ctx, n_ctx + n_hyp))

    relevant_pairs = []
    for i, j, sim in pairs:
        if (i in ctx_set and j in hyp_set) or (i in hyp_set and j in ctx_set):
            relevant_pairs.append((i, j, sim))

    if not relevant_pairs:
        return np.zeros(n_hyp)

    # Run NLI only on candidate pairs
    premises = [all_strs[i] for i, j, _ in relevant_pairs]
    hypotheses = [all_strs[j] for i, j, _ in relevant_pairs]
    contra_probs = scorer._bulk_contradiction(premises, hypotheses)

    # Build max-contradiction array per hypothesis
    max_contra = np.zeros(n_hyp)
    for (i, j, _), prob in zip(relevant_pairs, contra_probs):
        # Map global index to hypo index
        if j in hyp_set:
            h_idx = j - n_ctx
            max_contra[h_idx] = max(max_contra[h_idx], prob)
        elif i in hyp_set:
            h_idx = i - n_ctx
            max_contra[h_idx] = max(max_contra[h_idx], prob)

    return max_contra


# ---------------------------------------------------------------------------
#  Inter-agent coherence
# ---------------------------------------------------------------------------

def _compute_inter_agent_coherence(
    scorer: Any,
    agent_chains: List[AgentFactChain],
    tau: float = DEFAULT_TAU,
) -> Dict[str, Any]:
    """Compute inter-agent contradiction rate across the entire MAS.

    Uses FAISS to find cross-agent similar pairs, then NLI to detect
    contradictions only among those pairs.
    """
    # Flatten all agent facts with agent labels
    all_claims = []
    all_agents = []
    for chain in agent_chains:
        for claim in chain.agent_facts:
            all_claims.append(claim)
            all_agents.append(chain.agent_name)

    if len(all_claims) < 2:
        return {
            "score": 1.0,
            "flag": "excellent",
            "pairs_checked": 0,
            "contradictions": 0,
            "agent_pair_matrix": {},
        }

    # Embed all facts
    all_emb = scorer._embed_sentences(all_claims).astype(np.float32)

    # FAISS: get all high-similarity pairs
    all_pairs = get_candidate_pairs(all_emb, tau=tau)

    # Filter: cross-agent only
    cross_pairs = filter_cross_agent_pairs(all_pairs, all_agents)

    if not cross_pairs:
        return {
            "score": 1.0,
            "flag": "excellent",
            "pairs_checked": 0,
            "contradictions": 0,
            "agent_pair_matrix": {},
            "faiss_stats": {
                "total_facts": len(all_claims),
                "total_candidate_pairs": len(all_pairs),
                "cross_agent_pairs": 0,
            },
        }

    # Run NLI on cross-agent pairs
    premises = [all_claims[i] for i, j, _ in cross_pairs]
    hypotheses = [all_claims[j] for i, j, _ in cross_pairs]
    contra_probs = scorer._bulk_contradiction(premises, hypotheses)

    # Per agent-pair contradiction breakdown
    pair_data: Dict[str, Dict[str, Any]] = {}
    contradiction_count = 0
    contradiction_threshold = 0.5  # prob > 0.5 = contradiction

    for (i, j, sim), prob in zip(cross_pairs, contra_probs):
        a1, a2 = sorted([all_agents[i], all_agents[j]])
        key = f"{a1}|{a2}"
        if key not in pair_data:
            pair_data[key] = {"pairs_checked": 0, "contradictions": 0, "max_prob": 0.0}
        pair_data[key]["pairs_checked"] += 1
        pair_data[key]["max_prob"] = max(pair_data[key]["max_prob"], prob)
        if prob > contradiction_threshold:
            pair_data[key]["contradictions"] += 1
            contradiction_count += 1

    # Finalize rates
    for key in pair_data:
        d = pair_data[key]
        d["rate"] = d["contradictions"] / d["pairs_checked"] if d["pairs_checked"] > 0 else 0.0
        d["flag"] = _flag(1.0 - d["rate"])

    # Global inter-agent coherence
    total_checked = len(cross_pairs)
    inter_score = 1.0 - (contradiction_count / total_checked) if total_checked > 0 else 1.0
    inter_score = max(0.0, inter_score)

    return {
        "score": inter_score,
        "flag": _flag(inter_score),
        "pairs_checked": total_checked,
        "contradictions": contradiction_count,
        "agent_pair_matrix": pair_data,
        "faiss_stats": {
            "total_facts": len(all_claims),
            "total_pairs_possible": len(all_claims) * (len(all_claims) - 1) // 2,
            "total_candidate_pairs": len(all_pairs),
            "cross_agent_pairs": total_checked,
            "nli_reduction_pct": round(
                100.0 * (1.0 - total_checked / max(1, len(all_claims) * (len(all_claims) - 1) // 2)),
                1,
            ),
        },
    }


# ---------------------------------------------------------------------------
#  Main MAS scorer
# ---------------------------------------------------------------------------

def compute_mas_roscoe(
    fact_table: Dict[str, Any],
    scorer: Any,
    weights: Dict[str, float] = None,
    tau: float = DEFAULT_TAU,
    **kwargs,
) -> Dict[str, Any]:
    """Compute two-level MAS ROSCOE scores.

    INTRA-AGENT level:
        Consistency, Compliance, Feasibility, GraphCoherence (per agent)
        Agents are categorized as "with_tools" or "without_tools".

    INTER-AGENT level:
        InterAgentCoherence — cross-agent contradiction rate
    """
    weights = weights or {
        "w1": 0.30,   # consistency
        "w2": 0.30,   # compliance
        "w3": 0.15,   # feasibility
        "w4": 0.10,   # graph_coherence
        "w5": 0.15,   # inter_agent_coherence
    }
    agent_chains = build_agent_fact_chains(fact_table)

    if not agent_chains:
        return {"status": "no_agent_facts", "scores": {}}

    result = {"status": "scored", "scores": {}, "detail": {}}

    # ── INTRA-AGENT SCORING ──────────────────────────────────────────────
    per_agent = {}
    agents_with_tools = []
    agents_without_tools = []
    mas_progressive = {}

    for chain in agent_chains:
        n_facts = len(chain.agent_facts)
        prog_compliance = []
        prog_consistency = []

        # 1. Consistency (Agent vs Context)
        if not n_facts or not chain.tool_facts:
            consistency = 0.0
            prog_consistency = [0.0] * n_facts
        else:
            if chain.context_chain.sentence_embeddings is None:
                scorer._embed_chain_sentences(chain.context_chain)
            if chain.fact_chain.sentence_embeddings is None:
                scorer._embed_chain_sentences(chain.fact_chain)
                
            y_x = _embedding_alignment(chain.context_chain.sentence_embeddings, chain.fact_chain.sentence_embeddings)
            per_hypo_contra = _faiss_filtered_contradiction(
                scorer, chain.tool_facts, chain.agent_facts, tau=tau
            )
            
            for i in range(1, n_facts + 1):
                faithfulness_i = float(np.mean(y_x[:i]))
                contradiction_i = float(np.mean(per_hypo_contra[:i]))
                prog_consistency.append(max(0.0, faithfulness_i - contradiction_i))
            
            consistency = prog_consistency[-1] if prog_consistency else 0.0

        # 2. Compliance (Agent vs System)
        if not n_facts or not chain.system_facts:
            compliance = 1.0
            prog_compliance = [1.0] * n_facts
        else:
            per_hypo_contra = _faiss_filtered_contradiction(
                scorer, chain.system_facts, chain.agent_facts, tau=tau
            )
            for i in range(1, n_facts + 1):
                prog_compliance.append(1.0 - float(np.mean(per_hypo_contra[:i])))
            compliance = prog_compliance[-1] if prog_compliance else 1.0

        # 3. Feasibility (Tool vs System) — only for agents with tools
        if not chain.has_tools or not chain.tool_facts or not chain.system_facts:
            feasibility = 1.0
        else:
            per_hypo_contra = _faiss_filtered_contradiction(
                scorer, chain.system_facts, chain.tool_facts, tau=tau
            )
            feasibility = 1.0 - float(np.mean(per_hypo_contra))

        # 4. Reasoning Graph Coherence (per agent)
        gc_detail = reasoning_graph_score(chain.agent_facts, scorer)
        g_coherence = gc_detail["score"]

        # Weighted intra-agent score
        weighted = (
            weights["w1"] * consistency
            + weights["w2"] * compliance
            + weights["w3"] * feasibility
            + weights["w4"] * g_coherence
        )

        context_type = "tool_grounded" if chain.has_tools else "upstream_grounded"

        agent_result = {
            "weighted_score": weighted,
            "consistency": consistency,
            "compliance": compliance,
            "feasibility": feasibility,
            "graph_coherence": g_coherence,
            "graph_detail": gc_detail,
            "context_type": context_type,
            "num_facts": len(chain.agent_facts),
            "flags": {
                "consistency": _flag(consistency),
                "compliance": _flag(compliance),
                "feasibility": _flag(feasibility),
                "graph_coherence": _flag(g_coherence),
                "weighted": _flag(weighted),
            },
        }
        per_agent[chain.agent_name] = agent_result

        mas_progressive[chain.agent_name] = {
            "consistency": prog_consistency,
            "compliance": prog_compliance,
        }

        if chain.has_tools:
            agents_with_tools.append(chain.agent_name)
        else:
            agents_without_tools.append(chain.agent_name)

    # ── INTER-AGENT SCORING ──────────────────────────────────────────────
    inter_agent = _compute_inter_agent_coherence(scorer, agent_chains, tau=tau)
    
    # Global MAS Reasoning Graph (Level 2)
    all_agent_facts = []
    for chain in agent_chains:
        all_agent_facts.extend(chain.agent_facts)
    global_reasoning_detail = reasoning_graph_score(all_agent_facts, scorer)

    # ── AGGREGATE SCORES ─────────────────────────────────────────────────
    all_weighted = [v["weighted_score"] for v in per_agent.values()]
    all_consistency = [v["consistency"] for v in per_agent.values()]
    all_compliance = [v["compliance"] for v in per_agent.values()]
    all_feasibility = [v["feasibility"] for v in per_agent.values()]
    all_gc = [v["graph_coherence"] for v in per_agent.values()]

    # With/without tools averages
    wt_scores = {k: per_agent[k] for k in agents_with_tools}
    nt_scores = {k: per_agent[k] for k in agents_without_tools}

    def _avg(lst):
        return float(np.mean(lst)) if lst else 0.0

    # Final combined score includes inter-agent coherence and global reasoning
    inter_score = inter_agent["score"]
    global_reasoning_score = global_reasoning_detail.get("score", 0.0)
    
    w5 = weights.get("w5", 0.15)
    w6 = weights.get("w6", 0.10)
    # Re-normalize intra-agent weight to account for the new w6
    intra_weight = 1.0 - (w5 + w6)
    
    combined_avg = (_avg(all_weighted) * intra_weight) + (inter_score * w5) + (global_reasoning_score * w6)

    result["scores"] = {
        # Top-level aggregates
        "mas_combined_score": combined_avg,
        "mas_weighted_avg": _avg(all_weighted),
        "mas_consistency": _avg(all_consistency),
        "mas_compliance": _avg(all_compliance),
        "mas_feasibility": _avg(all_feasibility),
        "mas_graph_coherence": _avg(all_gc),
        "mas_inter_agent_coherence": inter_score,
        "mas_global_reasoning": global_reasoning_detail.get("score", 0.0),
        # Flags
        "flags": {
            "combined": _flag(combined_avg),
            "consistency": _flag(_avg(all_consistency)),
            "compliance": _flag(_avg(all_compliance)),
            "feasibility": _flag(_avg(all_feasibility)),
            "graph_coherence": _flag(_avg(all_gc)),
            "inter_agent": _flag(inter_score),
            "global_reasoning": _flag(global_reasoning_detail.get("score", 0.0)),
        },
    }

    result["detail"] = {
        "per_agent_weighted": per_agent,
        "inter_agent": inter_agent,
        "agent_groups": {
            "with_tools": agents_with_tools,
            "without_tools": agents_without_tools,
        },
        "group_averages": {
            "with_tools": {
                "consistency": _avg([wt_scores[a]["consistency"] for a in agents_with_tools]) if agents_with_tools else None,
                "compliance": _avg([wt_scores[a]["compliance"] for a in agents_with_tools]) if agents_with_tools else None,
                "feasibility": _avg([wt_scores[a]["feasibility"] for a in agents_with_tools]) if agents_with_tools else None,
                "graph_coherence": _avg([wt_scores[a]["graph_coherence"] for a in agents_with_tools]) if agents_with_tools else None,
            },
            "without_tools": {
                "consistency": _avg([nt_scores[a]["consistency"] for a in agents_without_tools]) if agents_without_tools else None,
                "compliance": _avg([nt_scores[a]["compliance"] for a in agents_without_tools]) if agents_without_tools else None,
                "graph_coherence": _avg([nt_scores[a]["graph_coherence"] for a in agents_without_tools]) if agents_without_tools else None,
            },
        },
    }

    result["mas_progressive"] = mas_progressive

    return result


# ---------------------------------------------------------------------------
#  Pretty-print
# ---------------------------------------------------------------------------

def print_mas_scores(result: Dict[str, Any]) -> None:
    """Print two-level MAS scores with flags."""
    scores = result.get("scores", {})
    detail = result.get("detail", {})
    per_agent = detail.get("per_agent_weighted", {})
    inter = detail.get("inter_agent", {})
    groups = detail.get("agent_groups", {})
    group_avgs = detail.get("group_averages", {})

    FLAG_ICONS = {
        "excellent": "🟢", "good": "🔵", "moderate": "🟡",
        "warning": "🟠", "critical": "🔴",
    }

    def _fi(flag):
        return FLAG_ICONS.get(flag, "⚪")

    def _fs(val, flag=None):
        f = flag or _flag(val)
        return f"{_fi(f)} {val:.4f} [{f}]"

    print("\n" + "=" * 70)
    print("  MAS ROSCOE — Two-Level Reasoning Evaluation")
    print("=" * 70)

    # ── Combined ──
    flags = scores.get("flags", {})
    print(f"\n  📊 COMBINED SCORE: {_fs(scores.get('mas_combined_score', 0), flags.get('combined'))}")

    # ── INTRA-AGENT LEVEL ──
    print("\n" + "─" * 70)
    print("  LEVEL 1: INTRA-AGENT (per agent)")
    print("─" * 70)

    # Agents WITH tools
    wt = groups.get("with_tools", [])
    if wt:
        print(f"\n  🔧 Agents WITH Tools ({len(wt)}): {', '.join(wt)}")
        wt_avg = group_avgs.get("with_tools", {})
        if wt_avg.get("consistency") is not None:
            print(f"     Avg Consistency  : {_fs(wt_avg['consistency'])}")
            print(f"     Avg Compliance   : {_fs(wt_avg['compliance'])}")
            print(f"     Avg Feasibility  : {_fs(wt_avg['feasibility'])}")
            print(f"     Avg Graph Coher. : {_fs(wt_avg['graph_coherence'])}")
        for a in wt:
            d = per_agent.get(a, {})
            fl = d.get("flags", {})
            print(f"\n     ┌─ {a} ({d.get('num_facts', 0)} facts, {d.get('context_type', '')})")
            print(f"     │  Consistency  : {_fs(d.get('consistency', 0), fl.get('consistency'))}")
            print(f"     │  Compliance   : {_fs(d.get('compliance', 0), fl.get('compliance'))}")
            print(f"     │  Feasibility  : {_fs(d.get('feasibility', 0), fl.get('feasibility'))}")
            print(f"     │  Graph Coher. : {_fs(d.get('graph_coherence', 0), fl.get('graph_coherence'))}")
            print(f"     └─ Weighted     : {_fs(d.get('weighted_score', 0), fl.get('weighted'))}")

    # Agents WITHOUT tools
    nt = groups.get("without_tools", [])
    if nt:
        print(f"\n  📝 Agents WITHOUT Tools ({len(nt)}): {', '.join(nt)}")
        nt_avg = group_avgs.get("without_tools", {})
        if nt_avg.get("consistency") is not None:
            print(f"     Avg Consistency  : {_fs(nt_avg['consistency'])}")
            print(f"     Avg Compliance   : {_fs(nt_avg['compliance'])}")
            print(f"     Avg Graph Coher. : {_fs(nt_avg['graph_coherence'])}")
        for a in nt:
            d = per_agent.get(a, {})
            fl = d.get("flags", {})
            print(f"\n     ┌─ {a} ({d.get('num_facts', 0)} facts, {d.get('context_type', '')})")
            print(f"     │  Consistency  : {_fs(d.get('consistency', 0), fl.get('consistency'))}")
            print(f"     │  Compliance   : {_fs(d.get('compliance', 0), fl.get('compliance'))}")
            print(f"     │  Graph Coher. : {_fs(d.get('graph_coherence', 0), fl.get('graph_coherence'))}")
            print(f"     └─ Weighted     : {_fs(d.get('weighted_score', 0), fl.get('weighted'))}")

    # ── INTER-AGENT LEVEL ──
    print("\n" + "─" * 70)
    print("  LEVEL 2: INTER-AGENT (cross-agent coherence)")
    print("─" * 70)
    print(f"\n  Inter-Agent Coherence : {_fs(inter.get('score', 0), inter.get('flag'))}")
    print(f"  Pairs checked         : {inter.get('pairs_checked', 0)}")
    print(f"  Contradictions found  : {inter.get('contradictions', 0)}")

    faiss_stats = inter.get("faiss_stats", {})
    if faiss_stats:
        print(f"  FAISS reduction       : {faiss_stats.get('nli_reduction_pct', 0):.1f}%"
              f" ({faiss_stats.get('cross_agent_pairs', 0)}/{faiss_stats.get('total_pairs_possible', 0)} pairs)")

    pair_matrix = inter.get("agent_pair_matrix", {})
    if pair_matrix:
        print("\n  Agent-Pair Contradiction Matrix:")
        for key, data in sorted(pair_matrix.items()):
            a1, a2 = key.split("|")
            print(f"    {a1} ↔ {a2}: "
                  f"{data['contradictions']}/{data['pairs_checked']} contradictions "
                  f"(rate={data['rate']:.3f}) {_fi(data.get('flag', 'moderate'))}")

    # ── Aggregate ──
    print("\n" + "─" * 70)
    print("  AGGREGATE SCORES")
    print("─" * 70)
    print(f"  Consistency           : {_fs(scores.get('mas_consistency', 0), flags.get('consistency'))}")
    print(f"  Compliance            : {_fs(scores.get('mas_compliance', 0), flags.get('compliance'))}")
    print(f"  Feasibility           : {_fs(scores.get('mas_feasibility', 0), flags.get('feasibility'))}")
    print(f"  Graph Coherence       : {_fs(scores.get('mas_graph_coherence', 0), flags.get('graph_coherence'))}")
    print(f"  Inter-Agent Coherence : {_fs(scores.get('mas_inter_agent_coherence', 0), flags.get('inter_agent'))}")
    print(f"  Global MAS Reasoning  : {_fs(scores.get('mas_global_reasoning', 0), flags.get('global_reasoning'))}")
    if "mas_loop_detection" in scores:
        print(f"  MAS Loop Detection    : {_fs(scores.get('mas_loop_detection', 0))}")
    print(f"  Weighted Average      : {_fs(scores.get('mas_weighted_avg', 0))}")
    print(f"  Combined Score        : {_fs(scores.get('mas_combined_score', 0), flags.get('combined'))}")
    print("=" * 70 + "\n")


# ---------------------------------------------------------------------------
#  Standalone wrapper
# ---------------------------------------------------------------------------

class MASRoscoeScorer:
    """Standalone wrapper for MAS metrics."""
    def __init__(self, **kwargs):
        from layers.artifact.roscoe.base import RoscoeFactScorer
        self.scorer = RoscoeFactScorer(**kwargs)

    def score(self, fact_table_path: str, **kwargs) -> Dict[str, Any]:
        return self.scorer.score_fact_table(fact_table_path, **kwargs)

