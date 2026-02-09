"""
Core Module
===========
Shared utilities and base classes for MAS examples.
"""

from core.llm import get_llm, LLMConfig
from core.state import BaseAgentState

__all__ = [
    "get_llm",
    "LLMConfig",
    "BaseAgentState",
]
