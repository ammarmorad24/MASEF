import json
import os
from typing import Dict, Any, List

def export_anchored_trace(fact_table: Dict[str, Any], roscoe_result: Dict[str, Any], output_path: str):
    """Combines flat fact lists and ROSCOE scores into an agent-anchored structure for LLM judges."""
    
    agent_facts_flat = fact_table.get("agent_facts", [])
    tool_facts_flat = fact_table.get("tool_facts", [])
    
    per_agent_scores = roscoe_result.get("detail", {}).get("per_agent_weighted", {})
    per_agent_explanations = roscoe_result.get("detail", {}).get("per_agent_explanations", {})
    receval_agent = roscoe_result.get("detail", {}).get("receval", {}).get("per_agent", {})
    
    agents = {}
    
    for f in agent_facts_flat:
        agent_name = f.get("agent", "unknown")
        if agent_name not in agents:
            agents[agent_name] = {
                "agent_name": agent_name,
                "facts": [],
                "scores": per_agent_scores.get(agent_name, {}),
                "explanations": per_agent_explanations.get(agent_name, {}),
                "receval": receval_agent.get(agent_name, {})
            }
        agents[agent_name]["facts"].append({
            "fact_id": f.get("fact_id"),
            "step": f.get("step"),
            "claim": f.get("claim")
        })
        
    anchored_data = {
        "run_id": roscoe_result.get("run_id"),
        "global_scores": roscoe_result.get("scores", {}),
        "global_explanations": roscoe_result.get("score_explanations", {}),
        "inter_agent_coherence": roscoe_result.get("detail", {}).get("inter_agent", {}),
        "agents": list(agents.values()),
        "tool_facts_ground_truth": tool_facts_flat
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(anchored_data, f, indent=2, ensure_ascii=False)
