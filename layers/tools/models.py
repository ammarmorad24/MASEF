"""
Data models for the Tool Layer.

The Tool Layer (Layer 3) focuses ONLY on:
  - Which tools exist and who owns them
  - Every tool invocation: input, output, timing, success/failure
  - Per-agent private knowledge (accumulated tool results)
  - Token / cost accounting per tool call

It does NOT care about:
  - Agent coordination or handoff logic    (Agent Layer)
  - Final output quality or hallucinations (Artifact Layer)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class ToolProfile:
    """Static description of a registered tool."""
    tool_name: str
    description: str
    parameters: dict                  # JSON Schema for the tool's arguments
    bound_to_agents: list[str]
    invoked: bool
    invocation_count: int


@dataclass
class ToolInvocation:
    """A single tool call that happened during execution."""
    invocation_id: str                # unique id (tool_call_id from the LLM)
    tool_name: str
    calling_agent: str                # which agent triggered this call
    arguments: dict                   # the arguments passed to the tool
    result: str                       # raw string result returned by the tool
    status: str                       # "success" | "error"
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    duration_ms: Optional[float] = None

    # Token / cost context from the LLM call that requested this tool
    llm_prompt_tokens: Optional[int] = None
    llm_completion_tokens: Optional[int] = None
    llm_total_tokens: Optional[int] = None
    llm_cost: Optional[float] = None
    llm_model: Optional[str] = None

    # Span linkage
    span_id: Optional[str] = None
    parent_span_id: Optional[str] = None
    session_id: Optional[str] = None
    step: Optional[int] = None

    # Raw I/O (full unprocessed text for traces output)
    raw_input: Optional[str] = None
    raw_output: Optional[str] = None


@dataclass
class AgentPrivateKnowledge:
    """Accumulated tool results that form an agent's private information.

    This is the ground truth of what an agent *actually knows* —
    the raw data it received from its tool calls.  Used downstream
    for message-manipulation scoring (comparing what an agent said
    vs. what it knew).
    """
    agent_name: str
    tool_results: list[ToolInvocation] = field(default_factory=list)

    @property
    def facts_received(self) -> list[str]:
        """Return the list of raw result strings this agent received."""
        return [inv.result for inv in self.tool_results if inv.status == "success"]

    @property
    def total_calls(self) -> int:
        return len(self.tool_results)

    @property
    def successful_calls(self) -> int:
        return sum(1 for inv in self.tool_results if inv.status == "success")

    @property
    def failed_calls(self) -> int:
        return sum(1 for inv in self.tool_results if inv.status == "error")


@dataclass
class SessionToolView:
    """Tool-execution view of a single session."""
    session_id: str
    trace_id: str

    # Ordered tool invocations
    tool_invocations: list[ToolInvocation] = field(default_factory=list)

    # Per-agent private knowledge (agent_name -> AgentPrivateKnowledge)
    agent_knowledge: dict[str, AgentPrivateKnowledge] = field(default_factory=dict)

    # Aggregates
    total_tool_calls: int = 0
    successful_tool_calls: int = 0
    failed_tool_calls: int = 0
    total_tool_time_ms: float = 0.0


@dataclass
class ToolLayerResult:
    """Complete Tool-Layer extraction from a trace file."""
    framework_name: str
    export_time: str

    # Static registry
    tool_profiles: dict[str, ToolProfile] = field(default_factory=dict)

    # Per-session views
    sessions: list[SessionToolView] = field(default_factory=list)

    # System-wide aggregates
    total_tools: int = 0
    total_invoked_tools: int = 0
    total_tool_calls: int = 0
    total_tool_time_ms: float = 0.0

    # Token / cost totals across all tool-triggering LLM calls
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)
