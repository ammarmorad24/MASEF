"""
Call Center State
=================
State schema for the call center workflow.
"""

from typing import Annotated, Optional
from typing_extensions import TypedDict

from langgraph.graph.message import add_messages


class CallCenterState(TypedDict):
    """
    State schema for the call center MAS.
    
    Attributes:
        messages: Conversation history with proper message merging
        customer_id: Optional customer identifier extracted from context
        next_action: Current routing decision (triage/billing/tech_support/end)
        session_id: Session identifier for tracing
    """
    messages: Annotated[list, add_messages]
    customer_id: Optional[str]
    next_action: str
    session_id: str
