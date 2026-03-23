"""
Data Analysis Team
==================
Multi-agent system for data analysis with bug injection capabilities.

Architecture:
    User Query → Planner Agent → Coder Agent → Execution Environment → Data
                                                              ↓
                                                          Analyst Agent
                                                              ↓
                                                          Reporter Agent

Bug Injection (30% probability):
    - Data-level: Missing values, outliers, schema mismatch, label noise
    - Code-level: Wrong column name, off-by-one bug, silent logic error
    - Reasoning-level: Ambiguous instructions, contradictory goals, missing constraints
    - Tool-level: Execution failure, partial outputs, truncated logs
"""

__version__ = "1.0.0-bug-injection"

from .registry import (
    TOOL_REGISTRY,
    AGENT_REGISTRY,
    COMMUNICATION_GRAPH,
    build_agents_registry,
    build_tools_registry,
    build_communication_graph,
)
from .graph import execute_data_analysis as run
from .database import setup_database
from .bug_injector import BugInjector

def get_bug_injector():
    """Get the current bug injector instance."""
    from .tools import get_bug_injector as _get_bug_injector
    return _get_bug_injector()

__all__ = [
    "run",
    "setup_database",
    "get_bug_injector",
    "TOOL_REGISTRY",
    "AGENT_REGISTRY",
    "COMMUNICATION_GRAPH",
    "build_agents_registry",
    "build_tools_registry",
    "build_communication_graph",
]
