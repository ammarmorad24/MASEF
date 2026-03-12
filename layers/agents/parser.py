"""
Agent Layer Parser (Layer 2 — Orchestration View)

Reads the raw trace JSON and reconstructs the Agent Flow DAG:
  1. Agent profiles from agents_registry
  2. Communication graph from communication_graph
  3. Per-session: step_id, agent_name, intent, next_agent, available_agents

Only extracts coordination / workflow / decision-making data.
Does NOT extract content, tokens, costs, or tool details.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

try:
    from models import (
        AgentProfile,
        CommunicationEdge,
        Handoff,
        AgentInvocation,
        SessionAgentView,
        AgentLayerResult,
    )
except ImportError:
    from layers.agents.models import (
        AgentProfile,
        CommunicationEdge,
        Handoff,
        AgentInvocation,
        SessionAgentView,
        AgentLayerResult,
    )


class AgentLayerParser:
    """Parses a MASEF trace JSON and returns an AgentLayerResult."""

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def parse_file(self, path: str | Path) -> AgentLayerResult:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        return self.parse(raw)

    def parse(self, raw: dict[str, Any]) -> AgentLayerResult:
        result = AgentLayerResult(
            framework_name=raw.get("agents_registry", {}).get("framework_name", ""),
            export_time=raw.get("export_time", ""),
        )

        self._parse_agent_profiles(raw, result)
        self._parse_communication_graph(raw, result)

        for raw_session in raw.get("sessions", []):
            session_view = self._parse_session(raw_session, result)
            result.sessions.append(session_view)

        result.total_sessions = len(result.sessions)
        return result

    # -----------------------------------------------------------------
    # Agent Profiles
    # -----------------------------------------------------------------

    def _parse_agent_profiles(self, raw: dict, result: AgentLayerResult) -> None:
        registry = raw.get("agents_registry", {})
        result.total_agents = registry.get("total_agents", 0)

        participating = 0
        for agent_raw in registry.get("agents", []):
            name = agent_raw["agent_name"]
            profile = AgentProfile(
                agent_name=name,
                description=agent_raw.get("description", ""),
                system_prompt=agent_raw.get("system_prompt", ""),
                tools_bound=agent_raw.get("tools_bound", []),
                framework_node=agent_raw.get("node_name", ""),
                can_communicate_with=agent_raw.get("can_communicate_with", []),
                participated=agent_raw.get("participated", False),
            )
            result.agent_profiles[name] = profile
            if profile.participated:
                participating += 1

        result.total_participating_agents = participating

    # -----------------------------------------------------------------
    # Communication Graph
    # -----------------------------------------------------------------

    def _parse_communication_graph(self, raw: dict, result: AgentLayerResult) -> None:
        comm = raw.get("communication_graph", {})
        result.entry_point = comm.get("entry_point")
        result.terminal_agents = comm.get("terminal_agents", [])
        result.adjacency_list = comm.get("adjacency_list", {})

        for edge in comm.get("edges", []):
            result.communication_edges.append(CommunicationEdge(
                source=edge["source"],
                target=edge["target"],
                condition=edge.get("condition"),
                edge_type=edge.get("edge_type", "unknown"),
                traversed=edge.get("traversed", False),
            ))

    # -----------------------------------------------------------------
    # Session Parsing
    # -----------------------------------------------------------------

    def _parse_session(
        self, raw_session: dict, result: AgentLayerResult
    ) -> SessionAgentView:

        spans = raw_session.get("spans", [])

        # Find root span for input/output/route
        root = self._find_root_span(spans)
        root_oi = root.get("openinference", {}) if root else {}
        root_attrs = root.get("attributes", {}) if root else {}

        # --- Build node_name -> agent_name map ---
        node_to_agent = self._build_node_map(result)

        session = SessionAgentView(
            session_id=raw_session.get("session_id", ""),
            trace_id=raw_session.get("trace_id", ""),
            input_query=root_oi.get("input_value"),
            final_output=root_oi.get("output_value"),
            route_taken=node_to_agent.get(
                root_attrs.get("route.taken", ""),
                root_attrs.get("route.taken"),  # fallback to raw value
            ),
            start_time=root.get("start_time") if root else None,
            end_time=root.get("end_time") if root else None,
            duration_ms=root.get("duration_ms") if root else None,
        )

        # ---- Pass 1: collect routing decisions (step → target_agent) ----
        # Also collect the intent from routing spans (the output_value of the
        # parent CHAIN span = the agent's reasoning / next_action).
        handoffs: list[Handoff] = []
        # Map: (agent_name, step) → routing target
        routing_targets: dict[tuple[str, int | None], str] = {}
        # Map: span_id → parsed CHAIN‐span output (for intent extraction)
        chain_outputs: dict[str, str] = {}

        for span in spans:
            span_name = span.get("name", "")
            agent_name = self._resolve_agent(span, node_to_agent)
            if agent_name is None:
                continue

            oi = span.get("openinference", {})
            oi_kind = span.get("attributes", {}).get("openinference.span.kind", "")

            # Cache CHAIN span outputs (used for intent extraction)
            if oi_kind == "CHAIN" and span_name in node_to_agent:
                chain_outputs[span.get("span_id", "")] = oi.get("output_value", "")

            # Routing spans → handoffs + routing_targets
            if span_name.startswith("route_"):
                target_node = oi.get("output_value", "")
                target_agent = node_to_agent.get(target_node)
                step = self._get_step(span)
                if target_agent and target_agent != agent_name:
                    handoffs.append(Handoff(
                        source_agent=agent_name,
                        target_agent=target_agent,
                        timestamp=span.get("start_time"),
                        step=step,
                    ))
                    routing_targets[(agent_name, step)] = target_agent

        # ---- Pass 2: build agent invocations with full schema ----
        invocations: list[AgentInvocation] = []
        active_set: set[str] = set()
        invocation_counter = 0

        for span in spans:
            agent_name = self._resolve_agent(span, node_to_agent)
            if agent_name is None:
                continue

            span_name = span.get("name", "")
            if span_name.startswith("route_"):
                continue  # already handled

            oi_kind = span.get("attributes", {}).get("openinference.span.kind", "")
            if oi_kind == "CHAIN" and span_name in node_to_agent:
                step = self._get_step(span)
                invocation_counter += 1

                # Extract intent from the CHAIN span output
                intent = self._extract_intent(span)

                # next_agent: check if this agent handed off at this step
                next_agent = routing_targets.get((agent_name, step))

                # available_agents: who COULD this agent communicate with
                profile = result.agent_profiles.get(agent_name)
                available = profile.can_communicate_with if profile else []

                # Capture span linkage and I/O text for traces
                span_id = span.get("span_id", "")
                parent_span_id = span.get("parent_span_id", "")
                oi = span.get("openinference", {})
                raw_input = oi.get("input_value", "")
                raw_output = oi.get("output_value", "")
                input_text = raw_input if isinstance(raw_input, str) else json.dumps(raw_input)
                output_text = raw_output if isinstance(raw_output, str) else json.dumps(raw_output)

                invocations.append(AgentInvocation(
                    step_id=f"step-{invocation_counter}",
                    agent_name=agent_name,
                    step=step,
                    start_time=span.get("start_time", ""),
                    end_time=span.get("end_time"),
                    duration_ms=span.get("duration_ms"),
                    status=span.get("status", ""),
                    intent=intent,
                    next_agent=next_agent,
                    available_agents=available,
                    span_id=span_id or None,
                    parent_span_id=parent_span_id or None,
                    input_text=input_text or None,
                    output_text=output_text or None,
                ))
                active_set.add(agent_name)

        # ---- Fallback: if no invocations found from spans, derive from
        #      the communication graph (traversed edges + participating agents) ----
        if not invocations and result.communication_edges:
            invocations, handoffs, active_set = self._derive_from_graph(result, session)

        # Sort by start_time (invocations may have empty start_time in fallback)
        invocations.sort(key=lambda inv: inv.start_time or "")
        handoffs.sort(key=lambda hf: hf.timestamp or "")

        session.handoffs = handoffs
        session.agent_invocations = invocations
        session.active_agents = sorted(active_set)

        # Derive route_taken if not already set — use terminal agents that participated
        if not session.route_taken and result.terminal_agents:
            for ta in result.terminal_agents:
                if ta in active_set:
                    session.route_taken = ta
                    break

        return session

    def _derive_from_graph(
        self, result: AgentLayerResult, session: SessionAgentView
    ) -> tuple[list[AgentInvocation], list[Handoff], set[str]]:
        """Derive invocations, handoffs, and active agents from the communication
        graph when per-agent spans are not available.

        Walks the traversed edges in topological order starting from the entry
        point, building a plausible execution sequence.
        """
        # Build traversed-edge adjacency
        traversed_adj: dict[str, list[str]] = {}
        for edge in result.communication_edges:
            if edge.traversed:
                traversed_adj.setdefault(edge.source, []).append(edge.target)

        # Participating agents
        participating = {
            name for name, profile in result.agent_profiles.items()
            if profile.participated
        }

        # BFS from entry_point following traversed edges
        visited_order: list[str] = []
        queue: list[str] = []
        visited: set[str] = set()

        if result.entry_point and result.entry_point in participating:
            queue.append(result.entry_point)
            visited.add(result.entry_point)

        while queue:
            current = queue.pop(0)
            visited_order.append(current)
            for target in traversed_adj.get(current, []):
                if target not in visited and target in participating:
                    visited.add(target)
                    queue.append(target)

        # Also add any participating agents not reachable via traversed edges
        for agent_name in participating:
            if agent_name not in visited:
                visited_order.append(agent_name)
                visited.add(agent_name)

        active_set = set(visited_order)

        # Build handoffs from traversed edges
        handoffs: list[Handoff] = []
        step_counter = 0
        for edge in result.communication_edges:
            if edge.traversed:
                step_counter += 1
                handoffs.append(Handoff(
                    source_agent=edge.source,
                    target_agent=edge.target,
                    timestamp=session.start_time,
                    step=step_counter,
                ))

        # Build invocations from visited order
        invocations: list[AgentInvocation] = []
        for i, agent_name in enumerate(visited_order, 1):
            profile = result.agent_profiles.get(agent_name)
            available = profile.can_communicate_with if profile else []

            # Determine next_agent from traversed edges
            targets = traversed_adj.get(agent_name, [])
            next_agent = targets[0] if len(targets) == 1 else None

            invocations.append(AgentInvocation(
                step_id=f"step-{i}",
                agent_name=agent_name,
                step=i,
                start_time=session.start_time or "",
                end_time=session.end_time,
                duration_ms=None,
                status="OK",
                intent=profile.description if profile else None,
                next_agent=next_agent,
                available_agents=available,
            ))

        return invocations, handoffs, active_set

    # -----------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------

    @staticmethod
    def _find_root_span(spans: list[dict]) -> Optional[dict]:
        for span in spans:
            if span.get("parent_span_id") is None:
                return span
        return None

    @staticmethod
    def _build_node_map(result: AgentLayerResult) -> dict[str, str]:
        """Map framework_node -> agent_name, including _tools variants."""
        mapping: dict[str, str] = {}
        for profile in result.agent_profiles.values():
            mapping[profile.framework_node] = profile.agent_name
        return mapping

    @staticmethod
    def _extract_intent(span: dict) -> Optional[str]:
        """Extract the agent's reasoning / intent from a CHAIN span.

        Looks for a `next_action` field in the span output JSON, or falls
        back to the first AI message content.  Returns None if nothing useful.
        """
        raw_output = span.get("openinference", {}).get("output_value", "")
        if not raw_output:
            return None
        try:
            parsed = json.loads(raw_output) if isinstance(raw_output, str) else raw_output
        except (json.JSONDecodeError, TypeError):
            return raw_output  # plain-text intent

        # next_action is the routing decision (e.g. "billing", "end")
        next_action = parsed.get("next_action")

        # Prefer next_action (the routing decision — this is the orchestration intent)
        # Only fall back to AI message content if no next_action exists
        if next_action:
            return next_action

        # Try to find the AI message content as fallback
        messages = parsed.get("messages", [])
        for msg in messages:
            if isinstance(msg, dict) and msg.get("type") == "ai" and msg.get("content"):
                return msg["content"]

        return None

    @staticmethod
    def _resolve_agent(span: dict, node_to_agent: dict[str, str]) -> Optional[str]:
        """Return the agent_name this span belongs to, or None if it's a framework span."""
        meta = AgentLayerParser._get_metadata(span)
        # Try common metadata keys for node identification across frameworks
        node_name = (
            meta.get("langgraph_node")
            or meta.get("node")
            or meta.get("agent_node")
            or ""
        )

        if not node_name:
            return None  # framework-level span

        # Direct match
        if node_name in node_to_agent:
            return node_to_agent[node_name]

        # _tools suffix → owning agent  (e.g. "billing_tools" → billing_agent)
        base = node_name.replace("_tools", "")
        if base in node_to_agent:
            return node_to_agent[base]

        return None

    @staticmethod
    def _get_metadata(span: dict) -> dict:
        meta_str = span.get("attributes", {}).get("metadata", "{}")
        try:
            return json.loads(meta_str) if isinstance(meta_str, str) else meta_str
        except (json.JSONDecodeError, TypeError):
            return {}

    @staticmethod
    def _get_step(span: dict) -> Optional[int]:
        meta = AgentLayerParser._get_metadata(span)
        # Try common metadata keys for step number across frameworks
        return (
            meta.get("langgraph_step")
            or meta.get("step")
            or meta.get("workflow_step")
        )
