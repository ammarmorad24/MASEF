"""
Research Team Example
======================
A multi-agent system (MAS) example demonstrating a parallel research workflow.

Architecture:
    Orchestrator -> Researcher 1 & Researcher 2 (Parallel) -> Writer -> Critic -> DB Saver
"""

from .registry import TOOL_REGISTRY, AGENT_REGISTRY, COMMUNICATION_GRAPH
from .graph import execute_research as run

__all__ = [
    "run",
    "TOOL_REGISTRY",
    "AGENT_REGISTRY",
    "COMMUNICATION_GRAPH"
]
