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
    
    # Metadata for linking and analysis
    span_id: Optional[str] = None
    parent_span_id: Optional[str] = None
    session_id: Optional[str] = None
    trace_id: Optional[str] = None
    
    # Smart Linking: references to tool outputs that informed this response
    context_tools: list[str] = field(default_factory=list) 
    # Raw message structure if needed for deep analysis
    raw_messages: list[dict] = field(default_factory=list)
    # Thinking/reasoning text separated from final output
    thinking_text: Optional[str] = None


@dataclass
class SessionArtifactView:
    """Artifact view of a single session."""
    session_id: str
    trace_id: str
    input_query: Optional[str] = None
    final_output: Optional[str] = None
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    duration_ms: Optional[float] = None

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

    # System-level context (Roles and Constraints)
    system_prompts: dict[str, str] = field(default_factory=dict)
    task_description: str = ""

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
        (compatible with the LLM fact-extraction prompt format).

        Model-level interactions (e.g. source="agent:openai/gpt-oss-20b") are
        resolved to their parent agent name using span_id/parent_span_id links.
        """
        # Build span_id -> source lookup for parent resolution
        span_index: dict[str, str] = {}
        span_parent: dict[str, str] = {}
        for session in self.sessions:
            for interaction in session.interactions:
                if interaction.span_id:
                    span_index[interaction.span_id] = interaction.source
                    if interaction.parent_span_id:
                        span_parent[interaction.span_id] = interaction.parent_span_id

        def is_model_source(source: str) -> bool:
            if '/' in source:
                return True
            name = source.split(':', 1)[-1] if ':' in source else source
            return any(kw in name.lower() for kw in ('gpt-', 'gptoss', 'claude', 'gemini', 'llama', 'mistral', 'gemma'))

        def resolve_parent(span_id: str) -> str:
            """Walk up parent chain to find a non-model agent source."""
            visited = set()
            current_parent = span_parent.get(span_id, "")
            while current_parent and current_parent not in visited:
                visited.add(current_parent)
                parent_source = span_index.get(current_parent, "")
                if parent_source and not is_model_source(parent_source):
                    return parent_source
                current_parent = span_parent.get(current_parent, "")
            return ""

        flat: list[dict] = []
        step = 0
        for session in self.sessions:
            for interaction in session.interactions:
                step += 1
                source = interaction.source

                # Resolve model-level sources to parent agent
                if is_model_source(source) and interaction.span_id:
                    resolved = resolve_parent(interaction.span_id)
                    if resolved:
                        source = resolved

                # Strip agent:/tool: prefix for clean source names
                if ':' in source:
                    source = source.split(':', 1)[1]

                flat.append({
                    "step": step,
                    "type": interaction.interaction_type,
                    "source": source,
                    "input": interaction.input_text,
                    "output": interaction.output_text,
                    "span_id": interaction.span_id or "",
                    "context_tools": interaction.context_tools,
                })
        return flat
