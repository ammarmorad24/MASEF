"""
Research Team State
====================
State definition for the parallel research team MAS.
"""

from typing import TypedDict, List, Dict, Any, Annotated
import operator
from langchain_core.messages import BaseMessage

# Define a custom reducer for dict updates
def _dict_last_value(old_dict: dict, new_dict: dict) -> dict:
    """Merge dictionaries, preferring the new values for existing keys."""
    if new_dict is None:
        return old_dict
    output = old_dict.copy()
    output.update(new_dict)
    return output

def _last_value(old_val, new_val):
    """Always take the latest value."""
    if new_val is None:
        return old_val
    return new_val

class ResearchTeamState(TypedDict):
    """Schema for the MAS state."""
    
    # Global messages (kept minimal to avoid corruption from parallel local tools)
    messages: Annotated[List[BaseMessage], operator.add]
    
    # Core state
    research_topic: str
    sub_topics: List[str]
    
    # Findings from parallel researchers
    # Use our custom dict reducer so parallel agents don't overwrite each other's keys entirely
    research_findings: Annotated[Dict[str, str], _dict_last_value]
    
    # Writer output
    draft: str
    
    # Critic output
    critique: str
    score: int
    revision_count: int
    approved: bool
    
    # Next node/action (needs a reducer if parallel nodes try to update the state)
    next_action: Annotated[str, _last_value]
    
    # Optional metadata
    session_id: str
