"""
Research Team Example
======================
A multi-agent system (MAS) example demonstrating a parallel research workflow.

Architecture:
    Orchestrator -> Researcher 1 & Researcher 2 (Parallel) -> Writer -> Critic -> DB Saver
"""

from .registry import (
    TOOL_REGISTRY,
    AGENT_REGISTRY,
    COMMUNICATION_GRAPH,
    build_agents_registry,
    build_tools_registry,
    build_communication_graph,
)
from .graph import execute_research as run
from .database import init_db as setup_database

__all__ = [
    "run",
    "setup_database",
    "TOOL_REGISTRY",
    "AGENT_REGISTRY",
    "COMMUNICATION_GRAPH",
    "build_agents_registry",
    "build_tools_registry",
    "build_communication_graph",
]
