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
    ignore_agents: Optional[List[str]] = None,
) -> List[AgentFactChain]:
    agent_facts_map = defaultdict(list)
    agent_steps = {}

    # Group agent facts and find their earliest step
    for fact in fact_table.get("agent_facts", []):
        name = _extract_name(fact.get("source", ""), fact.get("source_type", ""))
        claim = fact.get("claim", "")
        if name and claim:
            agent_facts_map[name].append(claim)
            step = fact.get("step", fact.get("fact_id", 0)) # Prefer step counter
            if name not in agent_steps or step < agent_steps[name]:
                agent_steps[name] = step

    # STRICT 1-TO-1 MAPPING: Collect and group tool facts by the exact calling agent
    tool_facts_map = defaultdict(list)
    for fact in fact_table.get("tool_facts", []):
        caller = fact.get("agent")
        if not caller:
            caller = _extract_name(fact.get("source", ""), fact.get("source_type", ""))
            
        claim = fact.get("claim", "")
        if caller and claim:
            tool_facts_map[caller].append(claim)
    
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

    # Sort agents chronologically to build cumulative downstream context
    _ignore = set(ignore_agents or [])
    sorted_agents = sorted(
        [a for a in agent_facts_map if a not in _ignore],
        key=lambda a: agent_steps.get(a, 0),
    )
    cumulative_upstream_facts = []

    for agent_name in sorted_agents:
        # Agent's context: specific system prompt + global mission
        agent_system = list(set(system_facts_map.get(agent_name, []) + global_system))
        
        # 1. STRICT MAPPING: Get ONLY tools called by THIS specific agent
        agent_specific_tools = tool_facts_map.get(agent_name, [])
        
        # 2. Context resolution:
        # If the agent called tools, judge them ONLY against their own tool outputs.
        # If they didn't (e.g., Writer/Critic), judge them against upstream agent facts.
        if agent_specific_tools:
            context_claims = agent_specific_tools
        elif cumulative_upstream_facts:
            context_claims = cumulative_upstream_facts.copy()
        else:
            context_claims = [""] # Fallback for very early agents with no tools

        chains.append(AgentFactChain(
            agent_name=agent_name,
            agent_facts=agent_facts_map[agent_name],
            tool_facts=context_claims, 
            system_facts=agent_system,
            fact_chain=FactChain(agent_facts_map[agent_name]),
            context_chain=FactChain(context_claims),
            system_chain=FactChain(agent_system if agent_system else [""]),
            step_order=agent_steps.get(agent_name, 0),
        ))
        
        # Add this agent's facts to the timeline for downstream agents
        cumulative_upstream_facts.extend(agent_facts_map[agent_name])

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
    ignore_agents = kwargs.get("ignore_agents", ["research_team_query", "user", "human_proxy", "triage"])
    agent_chains = build_agent_fact_chains(fact_table, ignore_agents=ignore_agents)
    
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
            "feasibility": feasibility,
            "flags": {
                "consistency_status": _evaluate_threshold(consistency, "consistency"),
                "compliance_status": _evaluate_threshold(compliance, "compliance"),
                "feasibility_status": _evaluate_threshold(feasibility, "feasibility")
            }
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
