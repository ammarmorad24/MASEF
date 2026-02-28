"""
Call Center Example
===================
A hierarchical MAS that routes customer queries to specialized agents.

Architecture:
- Triage Agent: Classifies intent (billing vs tech support)
- Billing Agent: Has SQL database access
- Tech Support Agent: Has web search access

Usage:
    from examples.call_center import run
    
    result = run(
        query="My transaction #881 failed",
        session_id="session-001"
    )
"""

from examples.call_center.graph import build_graph, execute_query
from examples.call_center.database import setup_database
from examples.call_center.state import CallCenterState
from examples.call_center.registry import build_agents_registry, build_tools_registry, build_communication_graph


def run(query: str, session_id: str = "default", **kwargs) -> dict:
    """
    Execute a call center query.
    
    Args:
        query: Customer's question
        session_id: Session identifier for tracing
        **kwargs: Additional configuration
        
    Returns:
        dict with messages, final_response, route_taken
    """
    # Ensure database exists
    setup_database()
    
    # Execute query through the graph
    return execute_query(query, session_id, **kwargs)


__all__ = [
    "run",
    "build_graph",
    "setup_database",
    "CallCenterState",
    "build_agents_registry",
    "build_tools_registry",
    "build_communication_graph",
]
