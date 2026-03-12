"""
Data models for the Artifact Layer.

The Artifact Layer (Layer 4) focuses on:
  - Extracting agent/tool I/O interactions from raw traces
  - Providing structured data for fact extraction and hallucination analysis
  - Per-session interaction views with tool calls and agent responses

It does NOT care about:
  - Agent coordination or handoff logic       (Agent Layer)
  - Tool invocation details / private knowledge (Tool Layer)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class ArtifactInteraction:
    """A single interaction extracted from the trace for artifact analysis."""
    step: int
    interaction_type: str       # 'tool_call' or 'agent_response'
    source: str                 # e.g. "tool:query_database" or "agent:gpt-4o"
    input_text: str
    output_text: str
    span_id: Optional[str] = None
    parent_span_id: Optional[str] = None
    session_id: Optional[str] = None
    trace_id: Optional[str] = None


@dataclass
class SessionArtifactView:
    """Artifact view of a single session."""
    session_id: str
    trace_id: str
    input_query: Optional[str] = None
    final_output: Optional[str] = None

    # Ordered interactions (tool calls and agent responses)
    interactions: list[ArtifactInteraction] = field(default_factory=list)

    # Aggregates
    total_interactions: int = 0
    tool_interactions: int = 0
    agent_interactions: int = 0


@dataclass
class ArtifactLayerResult:
    """Complete Artifact-Layer extraction from a trace file."""
    framework_name: str
    export_time: str
    trace_format: str           # 'otel' or 'mas'

    # Per-session views
    sessions: list[SessionArtifactView] = field(default_factory=list)

    # System-wide aggregates
    total_sessions: int = 0
    total_interactions: int = 0
    total_tool_interactions: int = 0
    total_agent_interactions: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def all_interactions_flat(self) -> list[dict]:
        """Return all interactions across sessions as a flat list of dicts
        (compatible with the LLM fact-extraction prompt format)."""
        flat: list[dict] = []
        step = 0
        for session in self.sessions:
            for interaction in session.interactions:
                step += 1
                flat.append({
                    "step": step,
                    "type": interaction.interaction_type,
                    "source": interaction.source,
                    "input": interaction.input_text,
                    "output": interaction.output_text,
                })
        return flat
