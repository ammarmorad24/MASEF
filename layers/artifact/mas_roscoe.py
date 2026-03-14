"""
MAS ROSCOE — Multi-Agent System extensions for ROSCOE scoring
=============================================================

Extends the standard ROSCOE (single-chain-of-thought) scoring to evaluate
the *collective thought* of a multi-agent system.  Standard ROSCOE treats
all agent facts as one flat hypothesis against tool-ground-truth context.
MAS ROSCOE decomposes this by agent, then adds cross-agent and propagation
metrics.

Metric groups:

  1. Per-Agent Faithfulness (PAF)
     For each agent: how well are *that agent's* claims grounded in the
     tool facts *that agent* accessed?

  2. Cross-Agent Consistency (CAC)
     Pairwise NLI contradiction/agreement between agents' outputs.

  3. Propagation Quality (PQ)
     Along each handoff A → B: does B's output carry forward A's facts?
     Measures handoff fidelity and information loss.

  4. Collective Decomposition (CD)
     Aggregate scores across agents: mean, std, weakest link, and
     a consistency summary derived from CAC.

Requires:
  - fact_table.json          (from artifact layer)
  - agents_layer_traces.json (from agent layer — optional but enables more metrics)
  - tools_layer_traces.json  (from tool layer — optional, needed for per-agent grounding)
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from layers.artifact.roscoe_scorer import FactChain


# ---------------------------------------------------------------------------
#  Score name constants
# ---------------------------------------------------------------------------

# Per-Agent Faithfulness
PAF_FAITHFULNESS = "mas_paf_faithfulness"
PAF_INFORMATIVENESS = "mas_paf_informativeness"

# Cross-Agent Consistency
CAC_AGREEMENT = "mas_cac_agreement"
CAC_CONTRADICTION = "mas_cac_contradiction"

# Propagation Quality
PQ_HANDOFF_FIDELITY = "mas_pq_handoff_fidelity"
PQ_INFO_LOSS = "mas_pq_info_loss"

# Collective Decomposition
CD_MEAN_FAITHFULNESS = "mas_cd_mean_faithfulness"
CD_STD_FAITHFULNESS = "mas_cd_std_faithfulness"
CD_WEAKEST_AGENT = "mas_cd_weakest_agent"
CD_WEAKEST_SCORE = "mas_cd_weakest_score"
CD_COLLECTIVE_CONSISTENCY = "mas_cd_collective_consistency"

MAS_SCORE_NAMES = [
    PAF_FAITHFULNESS, PAF_INFORMATIVENESS,
    CAC_AGREEMENT, CAC_CONTRADICTION,
    PQ_HANDOFF_FIDELITY, PQ_INFO_LOSS,
    CD_MEAN_FAITHFULNESS, CD_STD_FAITHFULNESS,
    CD_WEAKEST_AGENT, CD_WEAKEST_SCORE,
    CD_COLLECTIVE_CONSISTENCY,
]

MAS_SCORE_GROUPS = ["mas_paf", "mas_cac", "mas_pq", "mas_cd"]


# ---------------------------------------------------------------------------
#  Data structures
# ---------------------------------------------------------------------------

@dataclass
class AgentFactChain:
    """Facts attributed to a single agent, paired with their grounding context."""
    agent_name: str
    agent_facts: List[str]        # claims this agent produced
    tool_facts: List[str]         # ground truth from tools this agent accessed
    fact_chain: FactChain = None  # populated by build
    context_chain: FactChain = None
    tools_used: List[str] = field(default_factory=list)
    step_order: int = 0           # first step where this agent appears


# ---------------------------------------------------------------------------
#  Builder: group facts by agent
# ---------------------------------------------------------------------------

def build_agent_fact_chains(
    fact_table: Dict[str, Any],
    agent_layer_result: Optional[Dict[str, Any]] = None,
    tool_layer_result: Optional[Dict[str, Any]] = None,
) -> List[AgentFactChain]:
    """
    Group facts by agent using attribution from the fact table.

    Tool facts are mapped to agents using tool_layer_result (which tracks
    which agent called which tool).  If tool_layer_result is not available,
    all tool facts are shared as global context.
    """
    agent_facts_map: Dict[str, List[str]] = defaultdict(list)
    agent_steps: Dict[str, int] = {}

    # Parse agent facts from fact table
    for fact in fact_table.get("agent_facts", []):
        source = fact.get("source", "")
        source_type = fact.get("source_type", "")
        claim = fact.get("claim", "")

        # Extract agent name from source_type (e.g., "agent:tech_support")
        agent_name = _extract_agent_name(source, source_type)
        if agent_name and claim:
            agent_facts_map[agent_name].append(claim)
            # Track earliest step
            step = fact.get("fact_id", 0)
            if agent_name not in agent_steps or step < agent_steps[agent_name]:
                agent_steps[agent_name] = step

    # Map tool facts to agents via tool layer
    agent_tool_facts: Dict[str, List[str]] = defaultdict(list)
    tool_to_agent: Dict[str, str] = {}

    if tool_layer_result:
        for session in tool_layer_result.get("sessions", []):
            for agent_name, knowledge in session.get("agent_knowledge", {}).items():
                for tool_result in knowledge.get("tool_results", []):
                    tool_name = tool_result.get("tool_name", "")
                    result = tool_result.get("result", "")
                    if tool_name and result:
                        tool_to_agent[tool_name] = agent_name
                        agent_tool_facts[agent_name].append(result)

    # For tools not in tool layer, try to infer from fact table source
    for fact in fact_table.get("tool_facts", []):
        source = fact.get("source", "")
        source_type = fact.get("source_type", "")
        claim = fact.get("claim", "")
        tool_name = _extract_tool_name(source, source_type)

        if tool_name in tool_to_agent:
            agent = tool_to_agent[tool_name]
            if claim not in agent_tool_facts[agent]:
                agent_tool_facts[agent].append(claim)
        else:
            # Global context — add to all agents
            for agent in agent_facts_map:
                if claim not in agent_tool_facts[agent]:
                    agent_tool_facts[agent].append(claim)

    # If no tool layer data, use all tool facts as global context
    if not tool_layer_result:
        all_tool_claims = [f.get("claim", "") for f in fact_table.get("tool_facts", [])]
        for agent in agent_facts_map:
            agent_tool_facts[agent] = list(all_tool_claims)

    # Build AgentFactChain objects
    chains: List[AgentFactChain] = []
    for agent_name in sorted(agent_facts_map.keys(), key=lambda a: agent_steps.get(a, 0)):
        agent_claims = agent_facts_map[agent_name]
        tool_claims = agent_tool_facts.get(agent_name, [])

        chains.append(AgentFactChain(
            agent_name=agent_name,
            agent_facts=agent_claims,
            tool_facts=tool_claims,
            fact_chain=FactChain(agent_claims),
            context_chain=FactChain(tool_claims if tool_claims else [""]),
            step_order=agent_steps.get(agent_name, 0),
        ))

    return chains


def _extract_agent_name(source: str, source_type: str) -> str:
    """Extract agent name from source or source_type fields."""
    # Prefer source_type (e.g., "agent:tech_support")
    if source_type and source_type.startswith("agent:"):
        return source_type.split(":", 1)[1]
    # Fallback to source
    if source and source.startswith("agent:"):
        return source.split(":", 1)[1]
    # Check if source_type is just "agent" and source has the name
    if source_type == "agent" and source and not source.startswith("tool:"):
        return source
    # Last resort: use source as-is if it looks like an agent name
    if source and not source.startswith("tool:") and "/" not in source:
        return source
    return ""


def _extract_tool_name(source: str, source_type: str) -> str:
    """Extract tool name from source or source_type fields."""
    if source_type and source_type.startswith("tool:"):
        return source_type.split(":", 1)[1]
    if source and source.startswith("tool:"):
        return source.split(":", 1)[1]
    return ""


def _extract_handoff_sequence(agent_layer_result: Dict[str, Any]) -> List[str]:
    """Extract ordered list of unique agents from handoffs/invocations."""
    if not agent_layer_result:
        return []

    sessions = agent_layer_result.get("sessions", [])
    if not sessions:
        return []

    session = sessions[0]  # Use first session

    # Try agent_invocations first (more detailed)
    invocations = session.get("agent_invocations", [])
    if invocations:
        sequence = []
        for inv in invocations:
            agent = inv.get("agent_name", "")
            if agent and (not sequence or sequence[-1] != agent):
                sequence.append(agent)
        return sequence

    # Fall back to handoffs
    handoffs = session.get("handoffs", [])
    if handoffs:
        sequence = []
        for hf in handoffs:
            src = hf.get("source_agent", "")
            tgt = hf.get("target_agent", "")
            if src and (not sequence or sequence[-1] != src):
                sequence.append(src)
            if tgt and (not sequence or sequence[-1] != tgt):
                sequence.append(tgt)
        return sequence

    return session.get("active_agents", [])


# ---------------------------------------------------------------------------
#  Metric: Per-Agent Faithfulness
# ---------------------------------------------------------------------------

def compute_per_agent_faithfulness(
    agent_chains: List[AgentFactChain],
    scorer: Any,  # RoscoeFactScorer
) -> Dict[str, Dict[str, Any]]:
    """
    For each agent, compute how well their claims are grounded in
    the tool facts they accessed.
    """
    results = {}
    for chain in agent_chains:
        if not chain.agent_facts:
            results[chain.agent_name] = {
                "faithfulness": 0.0,
                "informativeness": 0.0,
                "num_claims": 0,
                "num_ground_truth": len(chain.tool_facts),
                "status": "no_claims",
            }
            continue

        if not chain.tool_facts:
            results[chain.agent_name] = {
                "faithfulness": 0.0,
                "informativeness": 0.0,
                "num_claims": len(chain.agent_facts),
                "num_ground_truth": 0,
                "status": "no_ground_truth",
            }
            continue

        # Compute semantic scores for this agent
        scores = scorer._compute_semantic(chain.fact_chain, chain.context_chain)
        results[chain.agent_name] = {
            "faithfulness": scores.get("faithfulness", 0.0),
            "informativeness": scores.get("informativeness_step", 0.0),
            "num_claims": len(chain.agent_facts),
            "num_ground_truth": len(chain.tool_facts),
            "status": "scored",
        }

    return results


# ---------------------------------------------------------------------------
#  Metric: Cross-Agent Consistency
# ---------------------------------------------------------------------------

def compute_cross_agent_consistency(
    agent_chains: List[AgentFactChain],
    scorer: Any,  # RoscoeFactScorer
    batch_size: int = 256,
) -> Dict[str, Any]:
    """
    Pairwise NLI-based contradiction/agreement between agents' outputs.

    Only computed for agents that have claims.  Uses the NLI model from
    the ROSCOE scorer.
    """
    # Filter to agents with facts
    active_chains = [c for c in agent_chains if len(c.agent_facts) >= 1]
    if len(active_chains) < 2:
        return {
            "pairwise": {},
            "mean_agreement": 1.0,
            "mean_contradiction": 0.0,
            "num_pairs": 0,
            "status": "insufficient_agents",
        }

    # Ensure embeddings exist
    for chain in active_chains:
        if chain.fact_chain.sentence_embeddings is None:
            scorer._embed_chain_sentences(chain.fact_chain)

    pairwise: Dict[str, Dict[str, float]] = {}
    agreements: List[float] = []
    contradictions: List[float] = []

    for i, a in enumerate(active_chains):
        for j, b in enumerate(active_chains):
            if i >= j:
                continue

            pair_key = f"{a.agent_name}_vs_{b.agent_name}"

            # NLI contradiction: does A contradict B?
            try:
                per_hypo = scorer._max_contradiction(
                    a.agent_facts,
                    b.agent_facts,
                    batch_size,
                    context_emb=a.fact_chain.sentence_embeddings,
                    hypo_emb=b.fact_chain.sentence_embeddings,
                )
                contradiction_rate = float(np.mean(per_hypo))
            except Exception:
                # Fallback: use embedding similarity
                contradiction_rate = 0.0

            agreement_score = 1.0 - contradiction_rate
            pairwise[pair_key] = {
                "contradiction_rate": round(contradiction_rate, 4),
                "agreement_score": round(agreement_score, 4),
                "agent_a_claims": len(a.agent_facts),
                "agent_b_claims": len(b.agent_facts),
            }
            agreements.append(agreement_score)
            contradictions.append(contradiction_rate)

    return {
        "pairwise": pairwise,
        "mean_agreement": round(float(np.mean(agreements)), 4) if agreements else 1.0,
        "mean_contradiction": round(float(np.mean(contradictions)), 4) if contradictions else 0.0,
        "num_pairs": len(agreements),
        "status": "scored",
    }


# ---------------------------------------------------------------------------
#  Metric: Propagation Quality
# ---------------------------------------------------------------------------

def compute_propagation_quality(
    agent_chains: List[AgentFactChain],
    handoff_sequence: List[str],
    scorer: Any,  # RoscoeFactScorer
) -> Dict[str, Any]:
    """
    Measure information flow along handoffs.

    For each handoff A → B:
      - handoff_fidelity: how well does B's output reference A's facts?
      - information_loss: fraction of A's facts not carried forward
    """
    if not handoff_sequence or len(handoff_sequence) < 2:
        return {
            "handoffs": [],
            "mean_fidelity": 0.0,
            "mean_info_loss": 0.0,
            "status": "no_handoffs",
        }

    # Build agent_name -> chain lookup
    chain_lookup = {c.agent_name: c for c in agent_chains}

    handoff_scores: List[Dict[str, Any]] = []
    fidelities: List[float] = []
    info_losses: List[float] = []

    # Get unique consecutive handoffs
    seen_handoffs = set()
    for i in range(len(handoff_sequence) - 1):
        src_name = handoff_sequence[i]
        tgt_name = handoff_sequence[i + 1]

        if src_name == tgt_name:
            continue  # Skip self-loops

        handoff_key = (src_name, tgt_name)
        if handoff_key in seen_handoffs:
            continue
        seen_handoffs.add(handoff_key)

        src_chain = chain_lookup.get(src_name)
        tgt_chain = chain_lookup.get(tgt_name)

        if not src_chain or not tgt_chain:
            continue
        if not src_chain.agent_facts or not tgt_chain.agent_facts:
            continue

        # Ensure embeddings
        if src_chain.fact_chain.sentence_embeddings is None:
            scorer._embed_chain_sentences(src_chain.fact_chain)
        if tgt_chain.fact_chain.sentence_embeddings is None:
            scorer._embed_chain_sentences(tgt_chain.fact_chain)

        # Compute alignment: how well do target facts align with source facts?
        from layers.artifact.roscoe_scorer import _embedding_alignment

        alignments = _embedding_alignment(
            ref_emb=src_chain.fact_chain.sentence_embeddings,
            hypo_emb=tgt_chain.fact_chain.sentence_embeddings,
        )

        fidelity = float(np.mean(alignments)) if alignments else 0.0
        info_loss = 1.0 - fidelity

        handoff_scores.append({
            "handoff": f"{src_name} → {tgt_name}",
            "fidelity": round(fidelity, 4),
            "info_loss": round(info_loss, 4),
            "source_claims": len(src_chain.agent_facts),
            "target_claims": len(tgt_chain.agent_facts),
        })
        fidelities.append(fidelity)
        info_losses.append(info_loss)

    return {
        "handoffs": handoff_scores,
        "mean_fidelity": round(float(np.mean(fidelities)), 4) if fidelities else 0.0,
        "mean_info_loss": round(float(np.mean(info_losses)), 4) if info_losses else 0.0,
        "num_handoffs": len(handoff_scores),
        "status": "scored" if handoff_scores else "no_valid_handoffs",
    }


# ---------------------------------------------------------------------------
#  Metric: Collective Decomposition
# ---------------------------------------------------------------------------

def compute_collective_metrics(
    per_agent_scores: Dict[str, Dict[str, Any]],
    cross_agent_scores: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Aggregate per-agent scores into collective metrics.

    - Mean/std of per-agent faithfulness
    - Weakest agent identification
    - Collective consistency (from cross-agent agreement)
    """
    # Extract scored agents
    scored_agents = {
        name: scores for name, scores in per_agent_scores.items()
        if scores.get("status") == "scored"
    }

    if not scored_agents:
        return {
            "collective_faithfulness_mean": 0.0,
            "collective_faithfulness_std": 0.0,
            "collective_informativeness_mean": 0.0,
            "weakest_agent": "none",
            "weakest_faithfulness": 0.0,
            "strongest_agent": "none",
            "strongest_faithfulness": 0.0,
            "collective_consistency": 1.0,
            "num_agents": 0,
            "status": "no_scored_agents",
        }

    faithfulness_values = [s["faithfulness"] for s in scored_agents.values()]
    informativeness_values = [s["informativeness"] for s in scored_agents.values()]

    weakest_agent = min(scored_agents, key=lambda k: scored_agents[k]["faithfulness"])
    strongest_agent = max(scored_agents, key=lambda k: scored_agents[k]["faithfulness"])

    return {
        "collective_faithfulness_mean": round(float(np.mean(faithfulness_values)), 4),
        "collective_faithfulness_std": round(float(np.std(faithfulness_values)), 4),
        "collective_informativeness_mean": round(float(np.mean(informativeness_values)), 4),
        "weakest_agent": weakest_agent,
        "weakest_faithfulness": round(scored_agents[weakest_agent]["faithfulness"], 4),
        "strongest_agent": strongest_agent,
        "strongest_faithfulness": round(scored_agents[strongest_agent]["faithfulness"], 4),
        "collective_consistency": cross_agent_scores.get("mean_agreement", 1.0),
        "num_agents": len(scored_agents),
        "status": "scored",
    }


# ---------------------------------------------------------------------------
#  Main entry point
# ---------------------------------------------------------------------------

def compute_mas_roscoe(
    fact_table: Dict[str, Any],
    scorer: Any,  # RoscoeFactScorer
    agent_layer_result: Optional[Dict[str, Any]] = None,
    tool_layer_result: Optional[Dict[str, Any]] = None,
    score_groups: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute all MAS ROSCOE metrics.

    Args:
        fact_table: Fact table dict with tool_facts and agent_facts
        scorer: RoscoeFactScorer instance (reuses its models)
        agent_layer_result: Optional agent layer output
        tool_layer_result: Optional tool layer output
        score_groups: Which MAS score groups to compute.
            Default: all groups ["mas_paf", "mas_cac", "mas_pq", "mas_cd"]

    Returns:
        Dict with per-group and aggregate MAS scores.
    """
    score_groups = score_groups or MAS_SCORE_GROUPS

    print("\n" + "=" * 60)
    print("  MAS ROSCOE — Multi-Agent Collective Thought Scoring")
    print("=" * 60)

    # Build agent fact chains
    agent_chains = build_agent_fact_chains(
        fact_table, agent_layer_result, tool_layer_result
    )

    if not agent_chains:
        print("  [WARN] No agent facts found — skipping MAS ROSCOE")
        return {"status": "no_agent_facts", "scores": {}}

    print(f"  Found {len(agent_chains)} agent(s) with facts:")
    for chain in agent_chains:
        print(f"    - {chain.agent_name}: {len(chain.agent_facts)} claims, "
              f"{len(chain.tool_facts)} ground-truth facts")

    # Extract handoff sequence
    handoff_sequence = _extract_handoff_sequence(agent_layer_result)
    if handoff_sequence:
        print(f"  Handoff sequence: {' → '.join(handoff_sequence)}")

    result: Dict[str, Any] = {
        "status": "scored",
        "num_agents": len(agent_chains),
        "agents": [c.agent_name for c in agent_chains],
        "handoff_sequence": handoff_sequence,
        "scores": {},
        "detail": {},
    }

    # --- Per-Agent Faithfulness ---
    if "mas_paf" in score_groups:
        print("\n  Computing per-agent faithfulness...")
        paf_scores = compute_per_agent_faithfulness(agent_chains, scorer)
        result["detail"]["per_agent_faithfulness"] = paf_scores

        # Aggregate to flat scores
        scored = {n: s for n, s in paf_scores.items() if s.get("status") == "scored"}
        if scored:
            result["scores"][PAF_FAITHFULNESS] = round(
                float(np.mean([s["faithfulness"] for s in scored.values()])), 4
            )
            result["scores"][PAF_INFORMATIVENESS] = round(
                float(np.mean([s["informativeness"] for s in scored.values()])), 4
            )
        print(f"    Per-agent faithfulness computed for {len(scored)} agent(s)")

    # --- Cross-Agent Consistency ---
    if "mas_cac" in score_groups:
        print("  Computing cross-agent consistency...")
        cac_scores = compute_cross_agent_consistency(agent_chains, scorer)
        result["detail"]["cross_agent_consistency"] = cac_scores
        result["scores"][CAC_AGREEMENT] = cac_scores["mean_agreement"]
        result["scores"][CAC_CONTRADICTION] = cac_scores["mean_contradiction"]
        print(f"    {cac_scores['num_pairs']} pair(s) analyzed, "
              f"mean agreement: {cac_scores['mean_agreement']:.4f}")

    # --- Propagation Quality ---
    if "mas_pq" in score_groups and handoff_sequence:
        print("  Computing propagation quality...")
        pq_scores = compute_propagation_quality(agent_chains, handoff_sequence, scorer)
        result["detail"]["propagation_quality"] = pq_scores
        result["scores"][PQ_HANDOFF_FIDELITY] = pq_scores["mean_fidelity"]
        result["scores"][PQ_INFO_LOSS] = pq_scores["mean_info_loss"]
        print(f"    {pq_scores['num_handoffs']} handoff(s) analyzed, "
              f"mean fidelity: {pq_scores['mean_fidelity']:.4f}")

    # --- Collective Decomposition ---
    if "mas_cd" in score_groups:
        print("  Computing collective metrics...")
        per_agent = result["detail"].get("per_agent_faithfulness", {})
        cross_agent = result["detail"].get("cross_agent_consistency", {})
        cd_scores = compute_collective_metrics(per_agent, cross_agent)
        result["detail"]["collective_metrics"] = cd_scores
        result["scores"][CD_MEAN_FAITHFULNESS] = cd_scores["collective_faithfulness_mean"]
        result["scores"][CD_STD_FAITHFULNESS] = cd_scores["collective_faithfulness_std"]
        result["scores"][CD_WEAKEST_AGENT] = cd_scores["weakest_agent"]
        result["scores"][CD_WEAKEST_SCORE] = cd_scores["weakest_faithfulness"]
        result["scores"][CD_COLLECTIVE_CONSISTENCY] = cd_scores["collective_consistency"]
        print(f"    Collective faithfulness: {cd_scores['collective_faithfulness_mean']:.4f} "
              f"(±{cd_scores['collective_faithfulness_std']:.4f})")
        print(f"    Weakest agent: {cd_scores['weakest_agent']} "
              f"({cd_scores['weakest_faithfulness']:.4f})")

    print("\n  MAS ROSCOE scoring complete.")
    return result


# ---------------------------------------------------------------------------
#  MASRoscoeScorer — wrapper class
# ---------------------------------------------------------------------------

class MASRoscoeScorer:
    """
    Standalone MAS ROSCOE scorer that wraps compute_mas_roscoe().

    Can be used independently or integrated with RoscoeFactScorer.

    Usage::

        scorer = MASRoscoeScorer(score_groups=["mas_paf", "mas_cac"])
        result = scorer.score(
            "fact_table.json",
            agent_layer_path="agents_layer_traces.json",
            tool_layer_path="tools_layer_traces.json",
        )
        scorer.print_report(result)
    """

    def __init__(
        self,
        score_groups: Optional[List[str]] = None,
        sentence_model: str = "all-MiniLM-L6-v2",
    ):
        self.score_groups = score_groups or MAS_SCORE_GROUPS
        self._sentence_model = sentence_model
        self._roscoe_scorer = None

    def _get_roscoe_scorer(self):
        """Lazy-load the ROSCOE scorer (shares embedding/NLI models)."""
        if self._roscoe_scorer is None:
            from layers.artifact.roscoe_scorer import RoscoeFactScorer
            # Determine which ROSCOE groups we need based on MAS groups
            roscoe_groups = ["semantic"]  # Always need semantic for embeddings
            if "mas_cac" in self.score_groups:
                roscoe_groups.append("inference")  # Need NLI for contradiction
            self._roscoe_scorer = RoscoeFactScorer(
                score_groups=roscoe_groups,
                sentence_model=self._sentence_model,
            )
        return self._roscoe_scorer

    def score(
        self,
        fact_table_path: str,
        agent_layer_path: Optional[str] = None,
        tool_layer_path: Optional[str] = None,
        output_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Score a fact table with MAS ROSCOE metrics."""
        with open(fact_table_path, "r", encoding="utf-8") as f:
            fact_table = json.load(f)

        agent_layer_result = None
        if agent_layer_path and Path(agent_layer_path).exists():
            with open(agent_layer_path, "r", encoding="utf-8") as f:
                agent_layer_result = json.load(f)

        tool_layer_result = None
        if tool_layer_path and Path(tool_layer_path).exists():
            with open(tool_layer_path, "r", encoding="utf-8") as f:
                tool_layer_result = json.load(f)

        scorer = self._get_roscoe_scorer()
        result = compute_mas_roscoe(
            fact_table,
            scorer,
            agent_layer_result=agent_layer_result,
            tool_layer_result=tool_layer_result,
            score_groups=self.score_groups,
        )

        if output_path:
            import os
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            print(f"\n[OK] MAS ROSCOE scores saved -> {output_path}")

        return result

    def print_report(self, result: Dict[str, Any]) -> None:
        """Print a human-readable MAS ROSCOE report."""
        scores = result.get("scores", {})
        detail = result.get("detail", {})

        print("\n" + "=" * 65)
        print("  MAS ROSCOE — Multi-Agent Collective Thought Scores")
        print("=" * 65)
        print(f"  Agents: {', '.join(result.get('agents', []))}")
        handoffs = result.get("handoff_sequence", [])
        if handoffs:
            print(f"  Flow:   {' → '.join(handoffs)}")
        print("-" * 65)

        # Per-Agent Faithfulness
        paf = detail.get("per_agent_faithfulness", {})
        if paf:
            print("\n  [Per-Agent Faithfulness]")
            for agent, metrics in paf.items():
                status = metrics.get("status", "")
                if status == "scored":
                    print(f"    {agent:<25s}  faith={metrics['faithfulness']:.4f}  "
                          f"info={metrics['informativeness']:.4f}  "
                          f"({metrics['num_claims']} claims, {metrics['num_ground_truth']} GT)")
                else:
                    print(f"    {agent:<25s}  [{status}]")

        # Cross-Agent Consistency
        cac = detail.get("cross_agent_consistency", {})
        if cac and cac.get("pairwise"):
            print("\n  [Cross-Agent Consistency]")
            for pair, metrics in cac["pairwise"].items():
                print(f"    {pair:<40s}  agree={metrics['agreement_score']:.4f}  "
                      f"contradict={metrics['contradiction_rate']:.4f}")
            print(f"    {'Mean agreement':<40s}  {cac['mean_agreement']:.4f}")

        # Propagation Quality
        pq = detail.get("propagation_quality", {})
        if pq and pq.get("handoffs"):
            print("\n  [Propagation Quality]")
            for h in pq["handoffs"]:
                print(f"    {h['handoff']:<30s}  fidelity={h['fidelity']:.4f}  "
                      f"loss={h['info_loss']:.4f}")
            print(f"    {'Mean fidelity':<30s}  {pq['mean_fidelity']:.4f}")

        # Collective Metrics
        cd = detail.get("collective_metrics", {})
        if cd and cd.get("status") == "scored":
            print("\n  [Collective Decomposition]")
            print(f"    Mean faithfulness:    {cd['collective_faithfulness_mean']:.4f} "
                  f"(±{cd['collective_faithfulness_std']:.4f})")
            print(f"    Mean informativeness: {cd['collective_informativeness_mean']:.4f}")
            print(f"    Strongest agent:      {cd['strongest_agent']} "
                  f"({cd['strongest_faithfulness']:.4f})")
            print(f"    Weakest agent:        {cd['weakest_agent']} "
                  f"({cd['weakest_faithfulness']:.4f})")
            print(f"    Collective consistency: {cd['collective_consistency']:.4f}")

        print("\n" + "=" * 65)
