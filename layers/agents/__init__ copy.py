"""
Agent Flow Layer — Layer 2 of the Multi-Agent Evaluation Framework (MASEF)
"The Brain of the System" — Orchestration View

Reconstructs the decision-making DAG from raw traces:
  - Agent profiles and participation
  - Communication graph (who CAN talk to whom)
  - Per-session: step_id, agent_name, intent, next_agent, available_agents
  - Handoffs and routing decisions

This layer does NOT handle:
  - Content / reasoning / hallucination (State / Context Layer)
  - Tool inputs / outputs / success rates (Task / Execution Layer)
  - Token counts, costs, LLM details
"""

from agent_layer.models import (
    AgentProfile,
    CommunicationEdge,
    Handoff,
    AgentInvocation,
    SessionAgentView,
    AgentLayerResult,
)
from agent_layer.parser import AgentLayerParser

__all__ = [
    "AgentProfile",
    "CommunicationEdge",
    "Handoff",
    "AgentInvocation",
    "SessionAgentView",
    "AgentLayerResult",
    "AgentLayerParser",
]
