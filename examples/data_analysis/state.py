"""
Data Analysis Team State
=========================
State definition for the data analysis MAS with bug injection.
"""

from typing import TypedDict, List, Dict, Any, Annotated, Optional
import operator
from langchain_core.messages import BaseMessage

# Define custom reducers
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

class DataAnalysisTeamState(TypedDict):
    """Schema for the data analysis MAS state."""

    # Global messages
    messages: Annotated[List[BaseMessage], operator.add]

    # Core state
    user_query: str
    analysis_plan: Dict[str, Any]

    # Coder outputs
    generated_code: str
    execution_result: str
    execution_success: bool

    # Bug injection tracking
    bug_injected: bool
    bug_type: Optional[str]
    bug_details: Optional[Dict[str, Any]]

    # Analyst output
    analysis_report: str
    insights: List[str]

    # Reporter output
    final_report: str

    # Next action
    next_action: Annotated[str, _last_value]

    # Optional metadata
    session_id: str
    dataset_info: Dict[str, Any]
