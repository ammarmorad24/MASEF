"""
MAS ROSCOE — Multi-Agent System extensions for ROSCOE scoring.
===============================================================
Two-level evaluation architecture:

  INTRA-AGENT (per agent):
    ├─ Agents WITH tools  → Consistency (agent↔tool), Compliance, Feasibility, ReasoningDepth
    └─ Agents WITHOUT tools → Consistency (agent↔upstream), Compliance, ReasoningDepth

  INTER-AGENT (across MAS):
    └─ InterAgentCoherence — cross-agent contradiction rate via FAISS+NLI

ReasoningDepth (w4) is an information-theoretic metric powered by ReCEval:
  - PVI (T5): measures cognitive work per reasoning step
  - InfoGain (GPT-2): measures goal progression per step
  When --receval is OFF, w4 is None and its weight is redistributed.

FAISS pre-filtering replaces O(N²) Cartesian NLI with O(N log N) ANN search.
"""

from __future__ import annotations

import re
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
from layers.artifact.roscoe.models import _force_free


# ---------------------------------------------------------------------------
#  Score quality flags
# ---------------------------------------------------------------------------

def _flag(score: float) -> str:
    """Return a quality label for a score in [0, 1]."""
    if score is None:
        return "unknown"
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

# ---------------------------------------------------------------------------
#  Meta-fact classification (ported from receval_artifact_adapter)
# ---------------------------------------------------------------------------

_META_PATTERNS = [
    r"^The (?:agent|orchestrator|researcher|writer|critic|planner|reviewer|analyzer|coordinator|assistant|solver|evaluator) (?:planned|considered|reasoned|decided|evaluated|understood|recalled|acknowledged|identified|recognized)",
    r"^The (?:agent|orchestrator|researcher|writer|critic|planner|reviewer|analyzer|coordinator|assistant|solver|evaluator) (?:planned to|decided to|considered using|chose to|thought about|reflected on)",
    r"^The (?:system|workflow|pipeline) (?:orchestrated|coordinated|delegated|routed)",
]
_META_REGEXES = [re.compile(p, re.IGNORECASE) for p in _META_PATTERNS]


def is_meta_fact(claim: str) -> bool:
    """True if the fact is about what the agent thought/planned (meta-reasoning)
    rather than a domain assertion."""
    for regex in _META_REGEXES:
        if regex.search(claim):
            return True
    return False


@dataclass
class AgentFactChain:
    """Facts attributed to a single agent, paired with their grounding context.

    Carries both the original flat fact chain (for ROSCOE compatibility) and
    domain/meta splits (for ReCEval PVI/InfoGain computation).
    """
    agent_name: str
    agent_facts: List[str]
    tool_facts: List[str]
    system_facts: List[str]
    fact_chain: FactChain = None
    context_chain: FactChain = None
    system_chain: FactChain = None
    step_order: int = 0
    has_tools: bool = False  # True if this agent called tools directly
    # ReCEval domain/meta splits
    domain_facts: List[str] = field(default_factory=list)
    meta_facts: List[str] = field(default_factory=list)
    domain_chain: Optional[FactChain] = None
    meta_chain: Optional[FactChain] = None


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

        # Split agent facts into domain vs meta-reasoning
        all_agent = agent_facts_map[agent_name]
        domain = [f for f in all_agent if not is_meta_fact(f)]
        meta = [f for f in all_agent if is_meta_fact(f)]

        chains.append(AgentFactChain(
            agent_name=agent_name,
            agent_facts=all_agent,
            tool_facts=context_claims,
            system_facts=agent_system,
            fact_chain=FactChain(all_agent),
            context_chain=FactChain(context_claims),
            system_chain=FactChain(agent_system if agent_system else [""]),
            step_order=agent_steps.get(agent_name, 0),
            has_tools=has_tools,
            domain_facts=domain,
            meta_facts=meta,
            domain_chain=FactChain(domain) if domain else None,
            meta_chain=FactChain(meta) if meta else None,
        ))

        cumulative_upstream_facts.extend(all_agent)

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
                "faiss_tau": tau,
                "total_facts": len(all_claims),
                "total_pairs_possible": len(all_claims) * (len(all_claims) - 1) // 2,
                "total_candidate_pairs": len(all_pairs),
                "cross_agent_pairs": 0,
                "nli_reduction_pct": 100.0,
                "faiss_recall_warning": len(all_claims) * (len(all_claims) - 1) // 2 > 10,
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
    trace_metrics: Dict[str, Any] = None,
    receval_enabled: bool = False,
    receval_infogain: bool = True,
    agent_hypotheses: Optional[Dict[str, str]] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Compute two-level MAS ROSCOE scores with optional ReCEval integration.

    INTRA-AGENT level:
        Consistency, Compliance, Feasibility, GraphCoherence (per agent)
        Agents are categorized as "with_tools" or "without_tools".

    INTER-AGENT level:
        InterAgentCoherence — cross-agent contradiction rate

    ReCEval (optional, enabled via receval_enabled=True):
        Per-agent PVI (domain + meta), InfoGain, Cognitive Depth,
        Global pipeline PVI, Knowledge Dump detection.

    VRAM lifecycle (T4-safe):
        Phase 1: NLI + embeddings for core ROSCOE
        Phase 2: Unload NLI, load PVI T5 models
        Phase 3: Unload PVI, load GPT-2-XL for InfoGain
    """
    weights = weights or {
        "w1": 0.25,   # consistency (tool grounding)
        "w2": 0.25,   # compliance (system prompt adherence)
        "w3": 0.15,   # feasibility (tool vs system conflict)
        "w4": 0.20,   # reasoning_depth (PVI + InfoGain via ReCEval)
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
        if not n_facts or not chain.has_tools or not chain.tool_facts or chain.tool_facts == [""]:
            consistency = None
            prog_consistency = [None] * n_facts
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
                val = faithfulness_i - contradiction_i
                prog_consistency.append(max(1e-4, val) if val <= 0 else val)
            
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
        if not chain.has_tools or not chain.tool_facts or chain.tool_facts == [""]:
            feasibility = None
        elif not chain.system_facts:
            feasibility = 1.0  # Tool agent with no system prompt → no conflict possible
        else:
            per_hypo_contra = scorer._max_contradiction(
                chain.system_facts, chain.tool_facts
            )
            feasibility = 1.0 - float(np.mean(per_hypo_contra))

        # 4. Reasoning Depth (populated by ReCEval Phase 2; None if --receval off)
        reasoning_depth = None

        # Weighted intra-agent score (safely handles None values)
        def _safe_weighted(metrics, w_dict):
            valid_w = 0.0
            score = 0.0
            for k, val in metrics.items():
                if val is not None:
                    valid_w += w_dict[k]
                    score += w_dict[k] * val
            # Normalize to the total valid weight, scaled by intra-agent portion (0.85)
            return (score / valid_w) * 0.85 if valid_w > 0 else 0.0

        metrics_map = {
            "w1": consistency,
            "w2": compliance,
            "w3": feasibility,
            "w4": reasoning_depth
        }
        weighted = _safe_weighted(metrics_map, weights)

        context_type = "tool_grounded" if chain.has_tools else "upstream_grounded"

        agent_result = {
            "weighted_score": weighted,
            "consistency": consistency,
            "compliance": compliance,
            "feasibility": feasibility,
            "reasoning_depth": reasoning_depth,
            "context_type": context_type,
            "num_facts": len(chain.agent_facts),
            "flags": {
                "consistency": _flag(consistency) if consistency is not None else "unknown",
                "compliance": _flag(compliance),
                "feasibility": _flag(feasibility) if feasibility is not None else "unknown",
                "reasoning_depth": _flag(reasoning_depth) if reasoning_depth is not None else "unknown",
                "weighted": _flag(weighted / 0.85), # Flag against a 1.0 scale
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

        # Free intermediate VRAM between agents to prevent accumulation
        _force_free()

    # ── INTER-AGENT SCORING ──────────────────────────────────────────────
    # Unload sentence model before inter-agent NLI to maximise free VRAM
    scorer.models.unload_sentence_model()
    inter_agent = _compute_inter_agent_coherence(scorer, agent_chains, tau=tau)

    # Collect all agent facts for global PVI (used in ReCEval phase)
    all_agent_facts = []
    for chain in agent_chains:
        all_agent_facts.extend(chain.agent_facts)

    # ── AGGREGATE SCORES ─────────────────────────────────────────────────
    all_weighted = [v["weighted_score"] for v in per_agent.values()]
    all_consistency = [v["consistency"] for v in per_agent.values()]
    all_compliance = [v["compliance"] for v in per_agent.values()]
    all_feasibility = [v["feasibility"] for v in per_agent.values()]
    all_rd = [v["reasoning_depth"] for v in per_agent.values()]

    # With/without tools averages
    wt_scores = {k: per_agent[k] for k in agents_with_tools}
    nt_scores = {k: per_agent[k] for k in agents_without_tools}

    def _avg(lst):
        valid = [x for x in lst if x is not None]
        return float(np.mean(valid)) if valid else None

    # Final combined score includes inter-agent coherence
    inter_score = inter_agent["score"]
    
    w5 = weights.get("w5", 0.15)
    intra_weight = 1.0 - w5
    
    avg_w = _avg(all_weighted)
    if avg_w is None: avg_w = 0.0
    combined_avg = (avg_w * intra_weight) + (inter_score * w5)

    result["scores"] = {
        # Top-level aggregates
        "mas_combined_score": combined_avg,
        "mas_weighted_avg": _avg(all_weighted),
        "mas_consistency": _avg(all_consistency),
        "mas_compliance": _avg(all_compliance),
        "mas_feasibility": _avg(all_feasibility),
        "mas_reasoning_depth": _avg(all_rd),
        "mas_inter_agent_coherence": inter_score,
        # Flags
        "flags": {
            "combined": _flag(combined_avg),
            "consistency": _flag(_avg(all_consistency)) if _avg(all_consistency) is not None else "unknown",
            "compliance": _flag(_avg(all_compliance)) if _avg(all_compliance) is not None else "unknown",
            "feasibility": _flag(_avg(all_feasibility)) if _avg(all_feasibility) is not None else "unknown",
            "reasoning_depth": _flag(_avg(all_rd)) if _avg(all_rd) is not None else "unknown",
            "inter_agent": _flag(inter_score),
        },
    }

    # Generate explanations
    from layers.artifact.roscoe.base import generate_score_explanation
    per_agent_explanations = {}
    for agent_name, scores_dict in per_agent.items():
        per_agent_explanations[agent_name] = {
            "weighted_score": generate_score_explanation("mas_weighted_avg", scores_dict.get("weighted_score")),
            "consistency": generate_score_explanation("mas_consistency", scores_dict.get("consistency")),
            "compliance": generate_score_explanation("mas_compliance", scores_dict.get("compliance")),
            "feasibility": generate_score_explanation("mas_feasibility", scores_dict.get("feasibility")),
            "reasoning_depth": generate_score_explanation("mas_reasoning_depth", scores_dict.get("reasoning_depth")),
        }

    result["detail"] = {
        "per_agent_weighted": per_agent,
        "per_agent_explanations": per_agent_explanations,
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
                "reasoning_depth": _avg([wt_scores[a]["reasoning_depth"] for a in agents_with_tools]) if agents_with_tools else None,
            },
            "without_tools": {
                "consistency": _avg([nt_scores[a]["consistency"] for a in agents_without_tools]) if agents_without_tools else None,
                "compliance": _avg([nt_scores[a]["compliance"] for a in agents_without_tools]) if agents_without_tools else None,
                "reasoning_depth": _avg([nt_scores[a]["reasoning_depth"] for a in agents_without_tools]) if agents_without_tools else None,
            },
        },
    }

    result["mas_progressive"] = mas_progressive

    # ── RECEVAL INTEGRATION ───────────────────────────────────────────────
    receval_detail = {}
    if receval_enabled:
        from layers.artifact.roscoe.receval_bridge import (
            compute_receval_for_agent,
            compute_global_pipeline_pvi,
            compute_infogain_chain,
            compute_reasoning_depth,
            detect_knowledge_dumps,
        )

        print("\n" + "─" * 70)
        print("  RECEVAL — Information-Theoretic Reasoning Metrics")
        print("─" * 70)

        # ── Phase 2: Unload NLI, load PVI ────────────────────────────────
        print("\n  Phase 2: PVI computation...")
        scorer.models.unload_nli()

        # Per-agent PVI (domain + meta + full)
        per_agent_receval = {}
        for chain in agent_chains:
            print(f"    Computing PVI for {chain.agent_name}...")
            agent_receval = compute_receval_for_agent(
                scorer.models, chain,
                compute_infogain=False,  # InfoGain in separate phase
            )
            per_agent_receval[chain.agent_name] = agent_receval

            # Compute reasoning depth (pure PVI for now; blended with InfoGain later if available)
            full_pvi = agent_receval["full_pvi"]
            if full_pvi.get("num_steps", 0) >= 2:
                pvi_mean = full_pvi["pvi_mean"]
                rd = compute_reasoning_depth(pvi_mean)  # σ(pvi_mean)
            else:
                # Single-fact agents can't produce meaningful PVI (σ(0)=0.5 is misleading)
                rd = None
            per_agent_receval[chain.agent_name]["reasoning_depth"] = rd

            # Inject reasoning_depth into the intra-agent result (w4)
            per_agent[chain.agent_name]["reasoning_depth"] = rd
            per_agent[chain.agent_name]["flags"]["reasoning_depth"] = _flag(rd)

        # Global pipeline PVI
        print("    Computing global pipeline PVI...")
        global_pvi = compute_global_pipeline_pvi(scorer.models, all_agent_facts)

        # ── Phase 3: Unload PVI, load GPT-2-XL for InfoGain ─────────────
        if receval_infogain:
            print("\n  Phase 3: InfoGain computation...")
            scorer.models.unload_pvi()

            hypotheses = agent_hypotheses or {}
            for chain in agent_chains:
                hyp = hypotheses.get(chain.agent_name, "")
                if not hyp and chain.agent_facts:
                    hyp = chain.agent_facts[-1]  # fallback: last fact as hypothesis

                if chain.domain_facts and len(chain.domain_facts) >= 2 and hyp:
                    print(f"    Computing InfoGain for {chain.agent_name}...")
                    ig = compute_infogain_chain(scorer.models, chain.domain_facts, hyp)
                    per_agent_receval[chain.agent_name]["infogain"] = ig
                else:
                    per_agent_receval[chain.agent_name]["infogain"] = {
                        "infogain_scores": [], "infogain_mean": 0.0,
                        "infogain_min": 0.0, "positive_steps": 0,
                        "negative_steps": 0, "num_steps": 0,
                    }

            # Upgrade reasoning_depth to blend PVI + InfoGain (Option A: 0.6σ(PVI) + 0.4σ(IG))
            for a in per_agent_receval:
                # Only blend if agent had enough steps for meaningful PVI
                if per_agent_receval[a].get("reasoning_depth") is None:
                    continue
                ig_mean = per_agent_receval[a].get("infogain", {}).get("infogain_mean")
                pvi_mean_a = per_agent_receval[a]["full_pvi"]["pvi_mean"]
                if ig_mean is not None and per_agent_receval[a].get("infogain", {}).get("num_steps", 0) > 0:
                    rd_blended = compute_reasoning_depth(pvi_mean_a, infogain_mean=ig_mean)
                    per_agent_receval[a]["reasoning_depth"] = rd_blended
                    per_agent[a]["reasoning_depth"] = rd_blended
                    per_agent[a]["flags"]["reasoning_depth"] = _flag(rd_blended)

            scorer.models.unload_infogain()
        else:
            scorer.models.unload_pvi()

        # ── Knowledge Dump Detection ────────────────────────────────────
        all_knowledge_dumps = []
        for chain in agent_chains:
            ar = per_agent_receval.get(chain.agent_name, {})
            pvi_data = ar.get("full_pvi", {})
            pvi_scores = pvi_data.get("pvi_scores", [])
            consistency = per_agent.get(chain.agent_name, {}).get("consistency") or 1.0

            dumps = detect_knowledge_dumps(
                chain.agent_name, chain.agent_facts,
                pvi_scores, consistency,
            )
            if dumps:
                per_agent_receval[chain.agent_name]["knowledge_dumps"] = dumps
                all_knowledge_dumps.extend(dumps)

        # ── Merge ReCEval into scores ───────────────────────────────────
        all_rd_receval = [per_agent_receval[a].get("reasoning_depth", 0.0) for a in per_agent_receval]
        all_pvi_mean = [per_agent_receval[a]["full_pvi"]["pvi_mean"] for a in per_agent_receval]

        result["scores"]["mas_reasoning_depth"] = _avg(all_rd_receval)
        result["scores"]["mas_pvi_mean"] = _avg(all_pvi_mean)
        result["scores"]["mas_global_pvi"] = global_pvi.get("pvi_mean", 0.0)
        result["scores"]["flags"]["reasoning_depth"] = _flag(_avg(all_rd_receval)) if _avg(all_rd_receval) is not None else "unknown"

        if any(per_agent_receval[a].get("infogain") for a in per_agent_receval):
            all_ig = [per_agent_receval[a].get("infogain", {}).get("infogain_mean", 0.0) for a in per_agent_receval]
            result["scores"]["mas_infogain_mean"] = _avg(all_ig)

        result["scores"]["mas_knowledge_dumps"] = len(all_knowledge_dumps)

        # ── Recompute weighted scores with reasoning_depth now populated ─
        # Since reasoning_depth was None during the initial _safe_weighted
        # call, we need to recompute per-agent weighted scores now that w4
        # has a real value.
        for a in per_agent:
            rd_val = per_agent[a].get("reasoning_depth")
            if rd_val is not None:
                metrics_recompute = {
                    "w1": per_agent[a]["consistency"],
                    "w2": per_agent[a]["compliance"],
                    "w3": per_agent[a]["feasibility"],
                    "w4": rd_val,
                }
                valid_w = 0.0
                score = 0.0
                for k, val in metrics_recompute.items():
                    if val is not None:
                        valid_w += weights[k]
                        score += weights[k] * val
                re_weighted = (score / valid_w) * 0.85 if valid_w > 0 else 0.0
                per_agent[a]["weighted_score"] = re_weighted
                per_agent[a]["flags"]["weighted"] = _flag(re_weighted / 0.85)

        # Recompute combined score
        all_weighted = [v["weighted_score"] for v in per_agent.values()]
        w5 = weights.get("w5", 0.15)
        intra_weight = 1.0 - w5
        
        avg_w = _avg(all_weighted)
        if avg_w is None: avg_w = 0.0
        combined_avg = (avg_w * intra_weight) + (inter_score * w5)
        
        result["scores"]["mas_combined_score"] = combined_avg
        result["scores"]["mas_weighted_avg"] = _avg(all_weighted)
        result["scores"]["flags"]["combined"] = _flag(combined_avg)

        receval_detail = {
            "per_agent": per_agent_receval,
            "global_pipeline_pvi": global_pvi,
            "knowledge_dumps": all_knowledge_dumps,
        }
        result["detail"]["receval"] = receval_detail

    if trace_metrics:
        result["trace_metrics"] = trace_metrics
        tsr = trace_metrics.get("tool_success_rate", {})
        if tsr:
            result["scores"]["mas_tool_success_rate"] = tsr.get("score", 1.0)
            result["scores"]["flags"]["tool_success_rate"] = _flag(tsr.get("score", 1.0))
        cd = trace_metrics.get("claim_diversity", {})
        if cd:
            result["scores"]["mas_claim_diversity"] = cd.get("score", 1.0)
        info_flow = trace_metrics.get("information_flow", {})
        if info_flow:
            result["scores"]["mas_information_flow"] = info_flow.get("score", 1.0)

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
        if val is None:
            return "⚪ N/A [unknown]"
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
            print(f"     Avg Reasoning    : {_fs(wt_avg['reasoning_depth'])}" if wt_avg.get('reasoning_depth') is not None else "")
        for a in wt:
            d = per_agent.get(a, {})
            fl = d.get("flags", {})
            print(f"\n     ┌─ {a} ({d.get('num_facts', 0)} facts, {d.get('context_type', '')})")
            print(f"     │  Consistency  : {_fs(d.get('consistency', 0), fl.get('consistency'))}")
            print(f"     │  Compliance   : {_fs(d.get('compliance', 0), fl.get('compliance'))}")
            print(f"     │  Feasibility  : {_fs(d.get('feasibility', 0), fl.get('feasibility'))}")
            print(f"     │  Reasoning    : {_fs(d.get('reasoning_depth', 0), fl.get('reasoning_depth'))}" if d.get('reasoning_depth') is not None else "")
            print(f"     └─ Weighted     : {_fs(d.get('weighted_score', 0), fl.get('weighted'))}")

    # Agents WITHOUT tools
    nt = groups.get("without_tools", [])
    if nt:
        print(f"\n  📝 Agents WITHOUT Tools ({len(nt)}): {', '.join(nt)}")
        nt_avg = group_avgs.get("without_tools", {})
        if nt_avg.get("consistency") is not None:
            print(f"     Avg Consistency  : {_fs(nt_avg['consistency'])}")
            print(f"     Avg Compliance   : {_fs(nt_avg['compliance'])}")
            print(f"     Avg Reasoning    : {_fs(nt_avg['reasoning_depth'])}" if nt_avg.get('reasoning_depth') is not None else "")
        for a in nt:
            d = per_agent.get(a, {})
            fl = d.get("flags", {})
            print(f"\n     ┌─ {a} ({d.get('num_facts', 0)} facts, {d.get('context_type', '')})")
            print(f"     │  Consistency  : {_fs(d.get('consistency', 0), fl.get('consistency'))}")
            print(f"     │  Compliance   : {_fs(d.get('compliance', 0), fl.get('compliance'))}")
            print(f"     │  Reasoning    : {_fs(d.get('reasoning_depth', 0), fl.get('reasoning_depth'))}" if d.get('reasoning_depth') is not None else "")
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
    rd_val = scores.get('mas_reasoning_depth')
    if rd_val is not None:
        print(f"  Reasoning Depth       : {_fs(rd_val, flags.get('reasoning_depth'))}")
    else:
        print(f"  Reasoning Depth       : ⚪ N/A [--receval required]")
    print(f"  Inter-Agent Coherence : {_fs(scores.get('mas_inter_agent_coherence', 0), flags.get('inter_agent'))}")
    if "mas_loop_detection" in scores:
        print(f"  MAS Loop Detection    : {_fs(scores.get('mas_loop_detection', 0))}")
    if "mas_tool_success_rate" in scores:
        print(f"  Tool Success Rate     : {_fs(scores.get('mas_tool_success_rate', 0), flags.get('tool_success_rate'))}")
    if "mas_claim_diversity" in scores:
        print(f"  Claim Diversity       : {_fs(scores.get('mas_claim_diversity', 0))}")
    if "mas_information_flow" in scores:
        print(f"  Information Flow      : {_fs(scores.get('mas_information_flow', 0))}")
    if "mas_reasoning_depth" in scores and "mas_pvi_mean" in scores:
        print(f"  Reasoning Depth (PVI) : {_fs(scores.get('mas_reasoning_depth', 0), flags.get('reasoning_depth'))}")
    if "mas_pvi_mean" in scores:
        print(f"  PVI Mean              : {scores.get('mas_pvi_mean', 0):.4f}")
    if "mas_global_pvi" in scores:
        print(f"  Global Pipeline PVI   : {scores.get('mas_global_pvi', 0):.4f}")
    if "mas_infogain_mean" in scores:
        print(f"  InfoGain Mean         : {scores.get('mas_infogain_mean', 0):.4f}")
    if "mas_knowledge_dumps" in scores:
        n_dumps = scores.get("mas_knowledge_dumps", 0)
        dump_icon = "🔴" if n_dumps > 0 else "🟢"
        print(f"  Knowledge Dumps       : {dump_icon} {n_dumps} detected")
    print(f"  Weighted Average      : {_fs(scores.get('mas_weighted_avg', 0))}")
    print(f"  Combined Score        : {_fs(scores.get('mas_combined_score', 0), flags.get('combined'))}")

    # ── ReCEval Detail ──
    receval = detail.get("receval", {})
    if receval:
        print("\n" + "─" * 70)
        print("  RECEVAL — Information-Theoretic Reasoning Metrics")
        print("─" * 70)

        receval_agents = receval.get("per_agent", {})
        for a, rd in receval_agents.items():
            domain_pvi = rd.get("domain_pvi", {})
            meta_pvi = rd.get("meta_pvi", {})
            full_pvi = rd.get("full_pvi", {})
            ig = rd.get("infogain", {})
            rd_score = rd.get("reasoning_depth", 0)

            print(f"\n  ┌─ {a}")
            print(f"  │  Reasoning Depth : {_fs(rd_score)}")
            if full_pvi.get("num_steps", 0) > 0:
                print(f"  │  Full PVI         : mean={full_pvi['pvi_mean']:.4f}  min={full_pvi['pvi_min']:.4f}  ({full_pvi['num_steps']} steps)")
            if domain_pvi.get("num_steps", 0) > 0:
                print(f"  │  Domain PVI       : mean={domain_pvi['pvi_mean']:.4f}  ({domain_pvi['num_steps']} steps)")
            if meta_pvi.get("num_steps", 0) > 0:
                print(f"  │  Meta PVI         : mean={meta_pvi['pvi_mean']:.4f}  ({meta_pvi['num_steps']} steps)")
            if ig.get("num_steps", 0) > 0:
                print(f"  │  InfoGain         : mean={ig['infogain_mean']:.4f}  (+{ig['positive_steps']}/-{ig['negative_steps']} steps)")

            dumps = rd.get("knowledge_dumps", [])
            if dumps:
                print(f"  │  ⚠️  Knowledge Dumps: {len(dumps)} facts flagged")
                for dump in dumps[:3]:  # Show top 3
                    print(f"  │      fact[{dump['fact_idx']}] PVI={dump['pvi']:.3f} — {dump['fact'][:80]}")
            print(f"  └─")

        # Global pipeline
        global_pvi = receval.get("global_pipeline_pvi", {})
        if global_pvi.get("num_steps", 0) > 0:
            print(f"\n  Global Pipeline PVI   : mean={global_pvi['pvi_mean']:.4f}  min={global_pvi['pvi_min']:.4f}  ({global_pvi['num_steps']} steps)")

        all_dumps = receval.get("knowledge_dumps", [])
        if all_dumps:
            print(f"\n  🔴 Total Knowledge Dumps: {len(all_dumps)} facts across all agents")

    # ── Trace-Direct Metrics ──
    trace_m = result.get("trace_metrics", {})
    if trace_m:
        print("\n" + "─" * 70)
        print("  TRACE-DIRECT METRICS (Tier 1)")
        print("─" * 70)
        tsr = trace_m.get("tool_success_rate", {})
        if tsr:
            print(f"  Tool Success Rate     : {_fs(tsr['score'])} ({tsr.get('succeeded',0)}/{tsr.get('total',0)} succeeded)")
            for tool, td in tsr.get("per_tool", {}).items():
                print(f"    {tool}: {td['succeeded']}/{td['total']} (rate={td['rate']:.3f})")
        cd = trace_m.get("claim_diversity", {})
        if cd:
            print(f"  Claim Diversity       : {_fs(cd['score'])}")
            for agent, div in cd.get("per_agent", {}).items():
                print(f"    {agent}: {div:.4f}")
        info = trace_m.get("information_flow", {})
        if info:
            print(f"  Information Flow      : {_fs(info['score'])}")
        cas = trace_m.get("cross_agent_similarity", {})
        if cas:
            print(f"  Echo Chamber Score    : {_fs(cas.get('echo_chamber_score', 1.0))}")
        tor = trace_m.get("thinking_output_ratio", {})
        if tor:
            print(f"  Thinking/Output Ratio : {tor.get('score', 0):.4f}")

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

