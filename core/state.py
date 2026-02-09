"""
Base State Definitions
======================
Shared state types for LangGraph agents.

All examples should extend BaseAgentState or use it directly.
"""

from typing import Annotated, Optional, Any, Dict, List
from typing_extensions import TypedDict

from langgraph.graph.message import add_messages


class BaseAgentState(TypedDict):
    """
    Base state for all MAS agents.
    
    Provides common fields that most agent systems need:
    - messages: Conversation history
    - session_id: Unique session identifier
    - metadata: Arbitrary key-value storage
    
    Extend this class for example-specific state:
    
        class CallCenterState(BaseAgentState):
            customer_id: Optional[str]
            next_action: str
    """
    # Conversation messages (uses add_messages reducer for proper merging)
    messages: Annotated[list, add_messages]
    
    # Session tracking
    session_id: Optional[str]
    
    # Flexible metadata storage
    metadata: Dict[str, Any]


class RoutingState(TypedDict):
    """
    Minimal state for routing/triage agents.
    
    Use when you only need to track messages and routing decision.
    """
    messages: Annotated[list, add_messages]
    next_action: str


class ToolCallState(TypedDict):
    """
    State for tracking tool execution.
    """
    messages: Annotated[list, add_messages]
    tool_calls: List[Dict[str, Any]]
    tool_results: List[Dict[str, Any]]
