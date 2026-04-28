"""
MAS ROSCOE — Multi-Agent System extensions for ROSCOE scoring.
Implements a weighted scoring system based on:
1. Consistency (Agent vs Tool)
2. Compliance (Agent vs System Prompt)
3. Feasibility (Tool vs System Prompt)
"""

from __future__ import annotations

import json
import numpy as np
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from layers.artifact.roscoe.base import FactChain, _embedding_alignment

@dataclass
class AgentFactChain:
    """Facts attributed to a single agent, paired with their grounding context."""
    agent_name: str
    agent_facts: List[str]
    tool_facts: List[str]
    system_facts: List[str]  # Role/Constraints for this agent
    fact_chain: FactChain = None
    context_chain: FactChain = None
    system_chain: FactChain = None
    step_order: int = 0

def _extract_name(source: str, source_type: str) -> str:
    if source_type and ":" in source_type:
        return source_type.split(":", 1)[1]
    if source and ":" in source:
        return source.split(":", 1)[1]
    return source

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
            step = fact.get("fact_id", 0)
            if name not in agent_steps or step < agent_steps[name]:
                agent_steps[name] = step

    # Build per-agent tool facts using calling_agent attribution
    tool_facts_raw = fact_table.get("tool_facts", [])
    has_calling_agent = any(f.get("calling_agent") for f in tool_facts_raw)

    if has_calling_agent:
        # Per-agent tool facts: each agent gets tool facts it invoked
        per_agent_tool_claims: Dict[str, List[str]] = defaultdict(list)
        for fact in tool_facts_raw:
            claim = fact.get("claim", "")
            if not claim:
                continue
            calling = fact.get("calling_agent", "")
            if calling:
                per_agent_tool_claims[calling].append(claim)

        # Agents that didn't invoke any tools still need tool context for
        # Consistency scoring — give them tool facts from agents they
        # communicate with (derived from agent_facts source ordering) or
        # fall back to all tool facts.
        all_agent_names = set(agent_facts_map.keys())
        for name in all_agent_names:
            if name not in per_agent_tool_claims:
                per_agent_tool_claims[name] = [f.get("claim", "") for f in tool_facts_raw if f.get("claim")]
    else:
        # Fallback: no calling_agent data available, use global tool facts
        all_tool_claims = [f.get("claim", "") for f in tool_facts_raw if f.get("claim")]
        per_agent_tool_claims = defaultdict(lambda: all_tool_claims)

    # Collect system facts
    system_facts_map = defaultdict(list)
    for fact in fact_table.get("system_facts", []):
        name = _extract_name(fact.get("source", ""), fact.get("source_type", ""))
        claim = fact.get("claim", "")
        if name and claim:
            system_facts_map[name].append(claim)

    chains = []
    # Use global mission as base for all agents if present
    global_system = system_facts_map.get("global", [])

    for agent_name in sorted(agent_facts_map.keys(), key=lambda a: agent_steps.get(a, 0)):
        # Agent's context: specific system prompt + global mission
        agent_system = list(set(system_facts_map.get(agent_name, []) + global_system))
        agent_tool_claims = per_agent_tool_claims.get(agent_name, [])

        chains.append(AgentFactChain(
            agent_name=agent_name,
            agent_facts=agent_facts_map[agent_name],
            tool_facts=agent_tool_claims,
            system_facts=agent_system,
            fact_chain=FactChain(agent_facts_map[agent_name]),
            context_chain=FactChain(agent_tool_claims if agent_tool_claims else [""]),
            system_chain=FactChain(agent_system if agent_system else [""]),
            step_order=agent_steps.get(agent_name, 0),
        ))
    return chains

def compute_mas_roscoe(
    fact_table: Dict[str, Any],
    scorer: Any,
    weights: Dict[str, float] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Computes weighted MAS ROSCOE:
    Score = w1 * Consistency (agent, tool) 
          + w2 * Compliance (agent, system)
          + w3 * Feasibility (tool, system)
    """
    weights = weights or {"w1": 0.4, "w2": 0.4, "w3": 0.2}
    agent_chains = build_agent_fact_chains(fact_table)
    
    if not agent_chains:
        return {"status": "no_agent_facts", "scores": {}}

    result = {"status": "scored", "scores": {}, "detail": {}}
    per_agent_results = {}

    for chain in agent_chains:
        # 1. Consistency (Agent vs Tool)
        # We use semantic alignment (faithfulness) and NLI contradiction
        # Consistency = (Entailment - Contradiction)
        if not chain.agent_facts or not chain.tool_facts:
            consistency = 0.0
        else:
            sem = scorer._compute_semantic(chain.fact_chain, chain.context_chain)
            faithfulness = sem.get("faithfulness", 0.0)
            per_hypo_contra = scorer._max_contradiction(chain.tool_facts, chain.agent_facts)
            contradiction = float(np.mean(per_hypo_contra))
            consistency = max(0.0, faithfulness - contradiction)

        # 2. Compliance (Agent vs System)
        # Agent must not contradict system constraints. We don't require repeating them.
        if not chain.agent_facts or not chain.system_facts:
            compliance = 1.0 # Assume compliant if no constraints
        else:
            per_hypo_contra = scorer._max_contradiction(chain.system_facts, chain.agent_facts)
            compliance = 1.0 - float(np.mean(per_hypo_contra))

        # 3. Feasibility (Tool vs System)
        # Do tool results contradict the mission/constraints?
        if not chain.tool_facts or not chain.system_facts:
            feasibility = 1.0
        else:
            per_hypo_contra = scorer._max_contradiction(chain.system_facts, chain.tool_facts)
            feasibility = 1.0 - float(np.mean(per_hypo_contra))

        # Weighted Agent Score
        weighted_score = (
            weights["w1"] * consistency +
            weights["w2"] * compliance +
            weights["w3"] * feasibility
        )

        per_agent_results[chain.agent_name] = {
            "weighted_score": weighted_score,
            "consistency": consistency,
            "compliance": compliance,
            "feasibility": feasibility
        }

    result["detail"]["per_agent_weighted"] = per_agent_results

    # Progressive MAS scoring — per-fact cumulative arrays per agent
    mas_progressive = {}
    for chain in agent_chains:
        if not chain.agent_facts:
            continue
        n_facts = len(chain.agent_facts)
        agent_prog = {"consistency": [], "compliance": [], "feasibility": [], "weighted_score": []}
        for i in range(1, n_facts + 1):
            prefix_facts = chain.agent_facts[:i]
            prefix_chain = FactChain(prefix_facts)

            # Consistency (prefix vs tool)
            if not prefix_facts or not chain.tool_facts:
                consistency = 0.0
            else:
                sem = scorer._compute_semantic(prefix_chain, chain.context_chain)
                faithfulness = sem.get("faithfulness", 0.0)
                per_hypo_contra = scorer._max_contradiction(chain.tool_facts, prefix_facts)
                contradiction = float(np.mean(per_hypo_contra))
                consistency = max(0.0, faithfulness - contradiction)

            # Compliance (prefix vs system)
            if not prefix_facts or not chain.system_facts:
                compliance = 1.0
            else:
                per_hypo_contra = scorer._max_contradiction(chain.system_facts, prefix_facts)
                compliance = 1.0 - float(np.mean(per_hypo_contra))

            # Feasibility (tool vs system) — doesn't change with agent prefix, but include for consistency
            if not chain.tool_facts or not chain.system_facts:
                feasibility = 1.0
            else:
                per_hypo_contra = scorer._max_contradiction(chain.system_facts, chain.tool_facts)
                feasibility = 1.0 - float(np.mean(per_hypo_contra))

            weighted_score = (
                weights["w1"] * consistency +
                weights["w2"] * compliance +
                weights["w3"] * feasibility
            )
            agent_prog["consistency"].append(consistency)
            agent_prog["compliance"].append(compliance)
            agent_prog["feasibility"].append(feasibility)
            agent_prog["weighted_score"].append(weighted_score)

        mas_progressive[chain.agent_name] = agent_prog

    if mas_progressive:
        result["mas_progressive"] = mas_progressive

    # Aggregates
    result["scores"]["mas_weighted_avg"] = float(np.mean([v["weighted_score"] for v in per_agent_results.values()]))
    result["scores"]["mas_consistency"] = float(np.mean([v["consistency"] for v in per_agent_results.values()]))
    result["scores"]["mas_compliance"] = float(np.mean([v["compliance"] for v in per_agent_results.values()]))
    result["scores"]["mas_feasibility"] = float(np.mean([v["feasibility"] for v in per_agent_results.values()]))

    return result

class MASRoscoeScorer:
    """Standalone wrapper for MAS metrics."""
    def __init__(self, **kwargs):
        from layers.artifact.roscoe.base import RoscoeFactScorer
        self.scorer = RoscoeFactScorer(**kwargs)

    def score(self, fact_table_path: str, **kwargs) -> Dict[str, Any]:
        return self.scorer.score_fact_table(fact_table_path, **kwargs)