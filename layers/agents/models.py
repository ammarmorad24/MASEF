"""
Data models for the Agent Layer.

The Agent Layer (Layer 2) focuses ONLY on:
  - Who are the agents
  - How they coordinate (handoffs, routing, delegation)
  - The decision-making graph / workflow (DAG)

It does NOT care about:
  - Content of messages (State / Context Layer)
  - Tool details, token counts, costs (Task / Execution Layer)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class AgentProfile:
    """Static description of a single agent."""
    agent_name: str
    description: str
    system_prompt: str
    tools_bound: list[str]
    framework_node: str          # internal identifier used by the framework
    can_communicate_with: list[str]
    participated: bool


@dataclass
class CommunicationEdge:
    """A possible communication link between two agents (from the registry)."""
    source: str
    target: str
    condition: Optional[str]
    edge_type: str
    traversed: bool


@dataclass
class Handoff:
    """An actual handoff that happened during a session."""
    source_agent: str
    target_agent: str
    timestamp: Optional[str] = None
    step: Optional[int] = None


@dataclass
class AgentInvocation:
    """One step in the execution DAG — matches the formal schema:
       step_id, agent_name, intent, next_agent, available_agents."""
    step_id: str                              # unique node id in the graph (e.g. "step-1")
    agent_name: str
    step: Optional[int]                       # sequential step number
    start_time: str
    end_time: Optional[str]
    duration_ms: Optional[float]
    status: str
    intent: Optional[str] = None              # reasoning / Chain-of-Thought behind the action
    next_agent: Optional[str] = None          # handoff target (who received control next)
    available_agents: list[str] = field(default_factory=list)  # "Roads Not Taken"
    span_id: Optional[str] = None
    parent_span_id: Optional[str] = None
    input_text: Optional[str] = None
    output_text: Optional[str] = None


@dataclass
class SessionAgentView:
    """Agent-Flow view of a single session."""
    session_id: str
    trace_id: str
    input_query: Optional[str]
    final_output: Optional[str]
    route_taken: Optional[str]

    # Session-level timing
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    duration_ms: Optional[float] = None

    # Ordered handoffs (who passed control to whom)
    handoffs: list[Handoff] = field(default_factory=list)

    # Ordered agent invocations (which agent ran, in what order)
    agent_invocations: list[AgentInvocation] = field(default_factory=list)

    # Which agents were active in this session
    active_agents: list[str] = field(default_factory=list)


@dataclass
class AgentLayerResult:
    """Complete Agent-Layer extraction from a trace file."""
    framework_name: str
    export_time: str

    # Static registry
    agent_profiles: dict[str, AgentProfile] = field(default_factory=dict)

    # Communication graph
    communication_edges: list[CommunicationEdge] = field(default_factory=list)
    adjacency_list: dict[str, list[str]] = field(default_factory=dict)
    entry_point: Optional[str] = None
    terminal_agents: list[str] = field(default_factory=list)

    # Per-session views
    sessions: list[SessionAgentView] = field(default_factory=list)

    # Counts
    total_agents: int = 0
    total_participating_agents: int = 0
    total_sessions: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)
