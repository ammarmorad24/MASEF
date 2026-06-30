"""
MAS REASONING — Multi-Agent reasoning scoring.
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

import re
import numpy as np
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from itertools import combinations

from layers.artifact.reasoning_eval.fact_scorer import FactChain, _embedding_alignment
from layers.artifact.processing.faiss_filter import (
    get_candidate_pairs,
    filter_cross_agent_pairs,
    DEFAULT_TAU,
)
from layers.artifact.processing.models import _force_free
from layers.artifact.reasoning_eval.reasoning_graph import reasoning_graph_score
from layers.artifact.reasoning_eval.cognitive import sigmoid_01

# Empirically chosen defaults; override via --rqs-weights for ablation runs.
RQS_WEIGHTS_DEFAULT = {
    "pvi":           0.35,
    "infogain":      0.25,
    "groundedness":  0.25,
    "consistency":   0.15,
}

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

# ---------------------------------------------------------------------------
#  Meta-fact classification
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

    Carries both the original flat fact chain (for scorer compatibility) and
    domain/meta splits (for PVI/InfoGain computation).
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
    # domain/meta splits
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


def _is_propositional(facts: List[str]) -> bool:
    """Constraint-violation (feasibility) can only be assessed against a real
    proposition, not a bare value like "Dopamine" or "42". True if at least one
    fact carries enough content (≥4 words) to be a checkable claim."""
    return any(len(str(f).split()) >= 4 for f in facts)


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

    # Dynamic threshold: use full Cartesian NLI (no FAISS filtering) when
    # the smaller side has ≤ 20 facts OR total pairs < 500.
    # This guarantees full NLI coverage for system-prompt comparisons
    # (compliance, feasibility) where the context side is small (2-5 facts),
    # while FAISS still handles the O(N²) cases (large upstream consistency,
    # inter-agent coherence with thousands of pairs).
    if min(n_ctx, n_hyp) <= 50 or n_ctx * n_hyp < 500:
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

def compute_mas_scores(
    fact_table: Dict[str, Any],
    scorer: Any,
    weights: Dict[str, float] = None,
    tau: float = DEFAULT_TAU,
    trace_metrics: Dict[str, Any] = None,
    cognitive_enabled: bool = False,
    cognitive_infogain: bool = True,
    agent_hypotheses: Optional[Dict[str, str]] = None,
    rqs_weights: Optional[Dict[str, float]] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Compute two-level MAS reasoning scores with optional cognitive integration.

    INTRA-AGENT level:
        Consistency, Compliance, Feasibility, GraphCoherence (per agent)
        Agents are categorized as "with_tools" or "without_tools".

    INTER-AGENT level:
        InterAgentCoherence — cross-agent contradiction rate

    Cognitive metrics (optional, enabled via cognitive_enabled=True):
        Per-agent PVI (domain + meta), InfoGain, Cognitive Depth,
        Global pipeline PVI, Knowledge Dump detection.

    VRAM lifecycle (T4-safe):
        Phase 1: NLI + embeddings for core reasoning
        Phase 2: Unload NLI, load PVI T5 models
        Phase 3: Unload PVI, load GPT-2-XL for InfoGain
    """
    weights = weights or {
        "w1": 0.25,   # consistency
        "w2": 0.25,   # compliance
        "w3": 0.15,   # feasibility
        "w4": 0.10,   # graph_coherence / cognitive_depth
        "w5": 0.15,   # inter_agent_coherence
        "w6": 0.10,   # global_reasoning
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
        alignment_final = 0.0
        non_contradiction_final = 0.0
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
                alignment_i = float(np.mean(y_x[:i]))
                non_contradiction_i = 1.0 - float(np.mean(per_hypo_contra[:i]))
                prog_consistency.append(alignment_i * non_contradiction_i)

            consistency = prog_consistency[-1] if prog_consistency else 0.0
            alignment_final = float(np.mean(y_x))
            non_contradiction_final = 1.0 - float(np.mean(per_hypo_contra))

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

        # 3. Feasibility (Tool vs System) — only meaningful with propositional
        #    tool outputs AND real system constraints. MMLU tool outputs are
        #    bare values ("Dopamine") and prompts are role descriptions, so NLI
        #    here is noise → report N/A (None) while staying vacuously feasible
        #    (1.0) for the weighted score so the agent isn't penalised.
        feasibility = None
        if (
            chain.has_tools
            and chain.tool_facts
            and chain.system_facts
            and _is_propositional(chain.tool_facts)
        ):
            per_hypo_contra = _faiss_filtered_contradiction(
                scorer, chain.system_facts, chain.tool_facts, tau=tau
            )
            feasibility = 1.0 - float(np.mean(per_hypo_contra))
        feas_for_weight = feasibility if feasibility is not None else 1.0

        # 4. Reasoning Graph Coherence (per agent)
        gc_detail = reasoning_graph_score(chain.agent_facts, scorer)
        g_coherence = gc_detail["score"]

        # Weighted intra-agent score
        weighted = (
            weights["w1"] * consistency
            + weights["w2"] * compliance
            + weights["w3"] * feas_for_weight
            + weights["w4"] * g_coherence
        )

        context_type = "tool_grounded" if chain.has_tools else "upstream_grounded"

        agent_result = {
            "weighted_score": weighted,
            "consistency": consistency,
            "alignment": alignment_final,
            "non_contradiction": non_contradiction_final,
            "compliance": compliance,
            "feasibility": feasibility,
            "graph_coherence": g_coherence,
            "graph_detail": gc_detail,
            "context_type": context_type,
            "num_facts": len(chain.agent_facts),
            "flags": {
                "consistency": _flag(consistency),
                "compliance": _flag(compliance),
                "feasibility": _flag(feasibility) if feasibility is not None else "n/a",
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

        # Free intermediate VRAM between agents to prevent accumulation
        _force_free()

    # ── INTER-AGENT SCORING ──────────────────────────────────────────────
    # Unload sentence model before inter-agent NLI to maximise free VRAM
    scorer.models.unload_sentence_model()
    inter_agent = _compute_inter_agent_coherence(scorer, agent_chains, tau=tau)
    
    # Global MAS Reasoning Graph (Level 2)
    all_agent_facts = []
    for chain in agent_chains:
        all_agent_facts.extend(chain.agent_facts)
    global_reasoning_detail = reasoning_graph_score(all_agent_facts, scorer)

    # ── CONCLUSION GROUNDEDNESS (per agent) ─────────────────────────────
    # Reference-free: is the agent's final answer SUPPORTED by its own prior
    # reasoning? Strict NLI entailment is structurally ~0 for terse/declarative
    # conclusions ("…SOLUTION_FOUND \\boxed{D}"), so support is measured as
    # semantic alignment (max cosine of the conclusion to its premises — the
    # same embedding signal used for `alignment`), gated by NLI non-contradiction
    # so a conclusion that contradicts its own premises is penalised.
    for chain in agent_chains:
        facts = chain.agent_facts
        if len(facts) < 2:
            # No prior reasoning to ground the conclusion against → N/A.
            per_agent[chain.agent_name]["conclusion_groundedness"] = None
            continue
        conclusion = facts[-1]
        premises = facts[:-1]
        prem_emb = scorer._embed_sentences(premises)
        conc_emb = scorer._embed_sentences([conclusion])
        align = _embedding_alignment(prem_emb, conc_emb)
        support = float(np.mean(align)) if align else 0.0
        contra = scorer._bulk_contradiction(premises, [conclusion] * len(premises))
        non_contra = 1.0 - float(np.mean(contra)) if contra else 1.0
        per_agent[chain.agent_name]["conclusion_groundedness"] = round(
            max(0.0, support * non_contra), 4
        )

    # ── AGGREGATE SCORES ─────────────────────────────────────────────────
    all_weighted = [v["weighted_score"] for v in per_agent.values()]
    all_consistency = [v["consistency"] for v in per_agent.values()]
    all_compliance = [v["compliance"] for v in per_agent.values()]
    all_feasibility = [per_agent[a]["feasibility"] for a in agents_with_tools]
    all_gc = [v["graph_coherence"] for v in per_agent.values()]

    # With/without tools averages
    wt_scores = {k: per_agent[k] for k in agents_with_tools}
    nt_scores = {k: per_agent[k] for k in agents_without_tools}

    def _avg(lst):
        vals = [x for x in lst if x is not None]
        return float(np.mean(vals)) if vals else 0.0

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
        "mas_entailment_graph_score": _avg(all_gc),
        "mas_inter_agent_coherence": inter_score,
        "mas_entailment_global_score": global_reasoning_detail.get("score", 0.0),
        # DEPRECATED: use mas_entailment_graph_score
        "mas_graph_coherence": _avg(all_gc),
        # DEPRECATED: use mas_entailment_global_score
        "mas_global_reasoning": global_reasoning_detail.get("score", 0.0),
        # Flags
        "flags": {
            "combined": _flag(combined_avg),
            "consistency": _flag(_avg(all_consistency)),
            "compliance": _flag(_avg(all_compliance)),
            "feasibility": _flag(_avg(all_feasibility)),
            "entailment_graph_score": _flag(_avg(all_gc)),
            "inter_agent": _flag(inter_score),
            "entailment_global_score": _flag(global_reasoning_detail.get("score", 0.0)),
            # DEPRECATED: use entailment_graph_score / entailment_global_score
            "graph_coherence": _flag(_avg(all_gc)),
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

    # ── COGNITIVE INTEGRATION ───────────────────────────────────────────────
    cognitive_detail = {}
    if cognitive_enabled:
        from layers.artifact.reasoning_eval.cognitive import (
            compute_cognitive_for_agent,
            compute_global_pipeline_pvi,
            compute_infogain_chain,
            compute_cognitive_depth,
            detect_knowledge_dumps,
        )

        print("\n" + "─" * 70)
        print("  COGNITIVE — Cognitive Reasoning Metrics")
        print("─" * 70)

        # ── Phase 2: Unload NLI, load PVI ────────────────────────────────
        print("\n  Phase 2: PVI computation...")
        scorer.models.unload_nli()

        # Per-agent PVI (domain + meta + full)
        per_agent_cognitive = {}
        for chain in agent_chains:
            print(f"    Computing PVI for {chain.agent_name}...")
            agent_cognitive = compute_cognitive_for_agent(
                scorer.models, chain,
                compute_infogain=False,  # InfoGain in separate phase
            )
            per_agent_cognitive[chain.agent_name] = agent_cognitive

            # Compute cognitive depth (pure PVI — no entailment blending)
            pvi_mean = agent_cognitive["full_pvi"]["pvi_mean"]
            cog_depth = compute_cognitive_depth(pvi_mean)
            per_agent_cognitive[chain.agent_name]["cognitive_depth"] = cog_depth

            # Update the per-agent result with cognitive depth
            per_agent[chain.agent_name]["cognitive_depth"] = cog_depth
            per_agent[chain.agent_name]["flags"]["cognitive_depth"] = _flag(cog_depth)

        # Global pipeline PVI
        print("    Computing global pipeline PVI...")
        global_pvi = compute_global_pipeline_pvi(scorer.models, all_agent_facts)

        # ── Phase 3: Unload PVI, load GPT-2-XL for InfoGain ─────────────
        if cognitive_infogain:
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
                    per_agent_cognitive[chain.agent_name]["infogain"] = ig
                else:
                    per_agent_cognitive[chain.agent_name]["infogain"] = {
                        "infogain_scores": [], "infogain_mean": 0.0,
                        "infogain_min": 0.0, "positive_steps": 0,
                        "negative_steps": 0, "num_steps": 0,
                    }

            scorer.models.unload_infogain()
        else:
            scorer.models.unload_pvi()

        # ── Knowledge Dump Detection ────────────────────────────────────
        all_knowledge_dumps = []
        for chain in agent_chains:
            ar = per_agent_cognitive.get(chain.agent_name, {})
            pvi_data = ar.get("full_pvi", {})
            pvi_scores = pvi_data.get("pvi_scores", [])
            consistency = per_agent.get(chain.agent_name, {}).get("consistency", 1.0)

            dumps = detect_knowledge_dumps(
                chain.agent_name, chain.agent_facts,
                pvi_scores, consistency,
            )
            if dumps:
                per_agent_cognitive[chain.agent_name]["knowledge_dumps"] = dumps
                all_knowledge_dumps.extend(dumps)

        # ── Merge cognitive into scores ───────────────────────────────────
        all_cog_depth = [per_agent_cognitive[a].get("cognitive_depth", 0.0) for a in per_agent_cognitive]
        all_pvi_mean = [per_agent_cognitive[a]["full_pvi"]["pvi_mean"] for a in per_agent_cognitive]

        result["scores"]["mas_cognitive_depth"] = _avg(all_cog_depth)
        result["scores"]["mas_pvi_mean"] = _avg(all_pvi_mean)
        result["scores"]["mas_global_pvi"] = global_pvi.get("pvi_mean", 0.0)
        result["scores"]["flags"]["cognitive_depth"] = _flag(_avg(all_cog_depth))

        if any(per_agent_cognitive[a].get("infogain") for a in per_agent_cognitive):
            all_ig = [per_agent_cognitive[a].get("infogain", {}).get("infogain_mean", 0.0) for a in per_agent_cognitive]
            result["scores"]["mas_infogain_mean"] = _avg(all_ig)

        result["scores"]["mas_knowledge_dumps"] = len(all_knowledge_dumps)

        # ── Rebalance weights for cognitive mode ──────────────────────────
        # When the user explicitly enables --cognitive, they're saying
        # "I care about reasoning depth." We promote cognitive_depth (w4)
        # from 0.10 to 0.20 and slightly reduce consistency/compliance
        # (0.25 → 0.20 each). Graph coherence (entailment-based) is
        # demoted to diagnostic-only since cognitive metrics exist precisely
        # because entailment alone is insufficient.
        cognitive_weights = {
            "w1": 0.20,   # consistency (was 0.25)
            "w2": 0.20,   # compliance  (was 0.25)
            "w3": 0.15,   # feasibility (unchanged)
            "w4": 0.20,   # cognitive_depth — pure PVI (was 0.10 graph_coherence)
        }

        # Recompute per-agent weighted scores with new weights + pure PVI
        for a in per_agent:
            cd = per_agent[a].get("cognitive_depth", per_agent[a]["graph_coherence"])
            feas = per_agent[a]["feasibility"]
            feas = feas if feas is not None else 1.0  # N/A → vacuously feasible
            per_agent[a]["weighted_score"] = (
                cognitive_weights["w1"] * per_agent[a]["consistency"]
                + cognitive_weights["w2"] * per_agent[a]["compliance"]
                + cognitive_weights["w3"] * feas
                + cognitive_weights["w4"] * cd
            )
            per_agent[a]["flags"]["weighted"] = _flag(per_agent[a]["weighted_score"])

        # Recompute combined score
        all_weighted = [v["weighted_score"] for v in per_agent.values()]
        w5 = weights.get("w5", 0.15)
        w6 = weights.get("w6", 0.10)
        intra_weight = 1.0 - (w5 + w6)
        combined_avg = (_avg(all_weighted) * intra_weight) + (inter_score * w5) + (global_reasoning_score * w6)
        result["scores"]["mas_combined_score"] = combined_avg
        result["scores"]["mas_weighted_avg"] = _avg(all_weighted)
        result["scores"]["flags"]["combined"] = _flag(combined_avg)

        cognitive_detail = {
            "per_agent": per_agent_cognitive,
            "global_pipeline_pvi": global_pvi,
            "knowledge_dumps": all_knowledge_dumps,
        }
        result["detail"]["cognitive"] = cognitive_detail

        # Reload NLI if anything downstream needs it
        # (currently nothing does, but defensive)

    # ── REASONING QUALITY SCORE (RQS) ──────────────────────────────────
    # Computed after cognitive integration so PVI/InfoGain are available.
    rqs_w = dict(rqs_weights or RQS_WEIGHTS_DEFAULT)
    cognitive_per_agent = cognitive_detail.get("per_agent", {}) if cognitive_detail else {}

    for chain in agent_chains:
        a = chain.agent_name
        ad = per_agent.get(a, {})
        cog = cognitive_per_agent.get(a, {})

        components = {}
        raw_weights = {}

        # PVI (unbounded → sigmoid)
        pvi_data = cog.get("full_pvi", {})
        pvi_mean = pvi_data.get("pvi_mean") if pvi_data.get("num_steps", 0) > 0 else None
        if pvi_mean is not None:
            components["pvi"] = round(sigmoid_01(pvi_mean, k=1.0), 4)
            raw_weights["pvi"] = rqs_w.get("pvi", 0.35)
        else:
            components["pvi"] = None

        # InfoGain (unbounded → sigmoid)
        ig_data = cog.get("infogain", {})
        ig_mean = ig_data.get("infogain_mean") if ig_data.get("num_steps", 0) > 0 else None
        if ig_mean is not None:
            components["infogain"] = round(sigmoid_01(ig_mean, k=1.0), 4)
            raw_weights["infogain"] = rqs_w.get("infogain", 0.25)
        else:
            components["infogain"] = None

        # Groundedness (already [0,1])
        gnd = ad.get("conclusion_groundedness")
        if gnd is not None:
            components["groundedness"] = round(gnd, 4)
            raw_weights["groundedness"] = rqs_w.get("groundedness", 0.25)
        else:
            components["groundedness"] = None

        # Consistency (already [0,1])
        cons = ad.get("consistency")
        if cons is not None:
            components["consistency"] = round(cons, 4)
            raw_weights["consistency"] = rqs_w.get("consistency", 0.15)
        else:
            components["consistency"] = None

        # Renormalize weights for present components
        present = {k: v for k, v in raw_weights.items() if components.get(k) is not None}
        if len(present) >= 2:
            w_sum = sum(present.values())
            norm_weights = {k: round(v / w_sum, 4) for k, v in present.items()}
            rqs_score = round(sum(norm_weights[k] * components[k] for k in norm_weights), 4)
        else:
            norm_weights = present
            rqs_score = None

        per_agent[a]["reasoning_quality_score"] = rqs_score
        per_agent[a]["reasoning_quality_components"] = components
        per_agent[a]["reasoning_quality_weights"] = norm_weights
        if rqs_score is not None:
            per_agent[a]["flags"]["reasoning_quality_score"] = _flag(rqs_score)

    # MAS-level RQS aggregate
    all_rqs = [per_agent[a].get("reasoning_quality_score") for a in per_agent]
    all_rqs_valid = [v for v in all_rqs if v is not None]
    mas_rqs = round(float(np.mean(all_rqs_valid)), 4) if all_rqs_valid else None

    # MAS-level component means
    comp_keys = ["pvi", "infogain", "groundedness", "consistency"]
    mas_rqs_components = {}
    for ck in comp_keys:
        vals = [per_agent[a].get("reasoning_quality_components", {}).get(ck)
                for a in per_agent]
        vals = [v for v in vals if v is not None]
        mas_rqs_components[ck] = round(float(np.mean(vals)), 4) if vals else None

    result["scores"]["mas_reasoning_quality_score"] = mas_rqs
    result["scores"]["mas_reasoning_quality_components"] = mas_rqs_components
    if mas_rqs is not None:
        result["scores"]["flags"]["reasoning_quality_score"] = _flag(mas_rqs)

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
            return "⚪ N/A [n/a]"
        f = flag or _flag(val)
        return f"{_fi(f)} {val:.4f} [{f}]"

    print("\n" + "=" * 70)
    print("  MAS REASONING — Two-Level Reasoning Evaluation")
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
            print(f"     Avg Entail. Graph : {_fs(wt_avg['graph_coherence'])}")
        for a in wt:
            d = per_agent.get(a, {})
            fl = d.get("flags", {})
            print(f"\n     ┌─ {a} ({d.get('num_facts', 0)} facts, {d.get('context_type', '')})")
            print(f"     │  Consistency  : {_fs(d.get('consistency', 0), fl.get('consistency'))}")
            print(f"     │  Compliance   : {_fs(d.get('compliance', 0), fl.get('compliance'))}")
            print(f"     │  Feasibility  : {_fs(d.get('feasibility', 0), fl.get('feasibility'))}")
            print(f"     │  Entail. Graph: {_fs(d.get('graph_coherence', 0), fl.get('graph_coherence'))}")
            print(f"     └─ Weighted     : {_fs(d.get('weighted_score', 0), fl.get('weighted'))}")

    # Agents WITHOUT tools
    nt = groups.get("without_tools", [])
    if nt:
        print(f"\n  📝 Agents WITHOUT Tools ({len(nt)}): {', '.join(nt)}")
        nt_avg = group_avgs.get("without_tools", {})
        if nt_avg.get("consistency") is not None:
            print(f"     Avg Consistency  : {_fs(nt_avg['consistency'])}")
            print(f"     Avg Compliance   : {_fs(nt_avg['compliance'])}")
            print(f"     Avg Entail. Graph: {_fs(nt_avg['graph_coherence'])}")
        for a in nt:
            d = per_agent.get(a, {})
            fl = d.get("flags", {})
            print(f"\n     ┌─ {a} ({d.get('num_facts', 0)} facts, {d.get('context_type', '')})")
            print(f"     │  Consistency  : {_fs(d.get('consistency', 0), fl.get('consistency'))}")
            print(f"     │  Compliance   : {_fs(d.get('compliance', 0), fl.get('compliance'))}")
            print(f"     │  Entail. Graph: {_fs(d.get('graph_coherence', 0), fl.get('graph_coherence'))}")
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
    print(f"  Entailment Graph      : {_fs(scores.get('mas_entailment_graph_score', 0), flags.get('entailment_graph_score'))}")
    print(f"  Inter-Agent Coherence : {_fs(scores.get('mas_inter_agent_coherence', 0), flags.get('inter_agent'))}")
    print(f"  Entailment Global     : {_fs(scores.get('mas_entailment_global_score', 0), flags.get('entailment_global_score'))}")
    if "mas_loop_detection" in scores:
        print(f"  MAS Loop Detection    : {_fs(scores.get('mas_loop_detection', 0))}")
    if "mas_tool_success_rate" in scores:
        print(f"  Tool Success Rate     : {_fs(scores.get('mas_tool_success_rate', 0), flags.get('tool_success_rate'))}")
    if "mas_claim_diversity" in scores:
        print(f"  Claim Diversity       : {_fs(scores.get('mas_claim_diversity', 0))}")
    if "mas_information_flow" in scores:
        print(f"  Information Flow      : {_fs(scores.get('mas_information_flow', 0))}")
    if "mas_cognitive_depth" in scores:
        print(f"  Cognitive Depth       : {_fs(scores.get('mas_cognitive_depth', 0), flags.get('cognitive_depth'))}")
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
    if scores.get("mas_reasoning_quality_score") is not None:
        print(f"  Reasoning Quality     : {_fs(scores.get('mas_reasoning_quality_score', 0), flags.get('reasoning_quality_score'))}")
    print(f"  Weighted Average      : {_fs(scores.get('mas_weighted_avg', 0))}")
    print(f"  Combined Score        : {_fs(scores.get('mas_combined_score', 0), flags.get('combined'))}")

    # ── Cognitive Detail ──
    cognitive = detail.get("cognitive", {})
    if cognitive:
        print("\n" + "─" * 70)
        print("  COGNITIVE — Cognitive Reasoning Metrics")
        print("─" * 70)

        cognitive_agents = cognitive.get("per_agent", {})
        for a, rd in cognitive_agents.items():
            domain_pvi = rd.get("domain_pvi", {})
            meta_pvi = rd.get("meta_pvi", {})
            full_pvi = rd.get("full_pvi", {})
            ig = rd.get("infogain", {})
            cd = rd.get("cognitive_depth", 0)

            print(f"\n  ┌─ {a}")
            print(f"  │  Cognitive Depth  : {_fs(cd)}")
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
        global_pvi = cognitive.get("global_pipeline_pvi", {})
        if global_pvi.get("num_steps", 0) > 0:
            print(f"\n  Global Pipeline PVI   : mean={global_pvi['pvi_mean']:.4f}  min={global_pvi['pvi_min']:.4f}  ({global_pvi['num_steps']} steps)")

        all_dumps = cognitive.get("knowledge_dumps", [])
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

class MASScorer:
    """Standalone wrapper for MAS metrics."""
    def __init__(self, **kwargs):
        from layers.artifact.reasoning_eval.fact_scorer import FactScorer
        self.scorer = FactScorer(**kwargs)

    def score(self, fact_table_path: str, **kwargs) -> Dict[str, Any]:
        return self.scorer.score_fact_table(fact_table_path, **kwargs)

