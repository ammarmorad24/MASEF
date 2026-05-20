"""Parser for the Performance & Resource Evaluation Layer.

Extracts performance-relevant data from raw trace JSON:
span timings, token counts, model names, and agent/tool attribution.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from layers.performance.models import (
    AgentPerformance,
    PerformanceLayerResult,
    SessionPerformance,
    SpanTiming,
    ToolPerformance,
)


def _percentile(sorted_values: list[float], p: float) -> float | None:
    """Compute the p-th percentile (0-100) from a sorted list."""
    if not sorted_values:
        return None
    k = (len(sorted_values) - 1) * (p / 100.0)
    f = int(k)
    c = f + 1
    if c >= len(sorted_values):
        return sorted_values[f]
    return sorted_values[f] + (k - f) * (sorted_values[c] - sorted_values[f])


def _extract_span_kind(span: dict[str, Any]) -> str:
    """Determine span kind from openinference or attributes."""
    oi = span.get("openinference", {})
    if oi.get("span_kind"):
        return oi["span_kind"]
    attrs = span.get("attributes", {})
    kind = attrs.get("openinference.span.kind", "")
    if kind:
        return kind
    name = span.get("name", "").lower()
    if any(kw in name for kw in ("chat", "generate", "llm", "completion")):
        return "LLM"
    if name.startswith("tool:") or "tool" in name:
        return "TOOL"
    return "CHAIN"


def _extract_agent_name(span: dict[str, Any], span_agent_map: dict[str, str] | None, node_agent_map: dict[str, str] | None = None) -> str | None:
    """Resolve agent name from span metadata or cross-layer mapping."""
    # 1. Direct openinference attribute
    oi = span.get("openinference", {})
    if oi.get("agent_name"):
        return _resolve_via_node_map(oi["agent_name"], node_agent_map)

    # 2. From attributes
    attrs = span.get("attributes", {})
    agent_name = attrs.get("agent_name") or attrs.get("openinference.agent.name")
    if agent_name:
        return _resolve_via_node_map(agent_name, node_agent_map)

    # 3. From langgraph node metadata
    metadata_str = attrs.get("metadata", "")
    if isinstance(metadata_str, str) and metadata_str:
        try:
            meta = json.loads(metadata_str)
            node = meta.get("langgraph_node", "")
            if node:
                # Strip _tools suffix
                if node.endswith("_tools"):
                    node = node[:-6]
                return _resolve_via_node_map(node, node_agent_map)
        except (json.JSONDecodeError, TypeError):
            pass

    # 4. From span_id cross-layer mapping
    span_id = span.get("span_id", "")
    if span_agent_map and span_id in span_agent_map:
        return span_agent_map[span_id]

    # 5. From span name matched against known node/agent names
    span_name = span.get("name", "")
    if span_name and node_agent_map:
        if span_name in node_agent_map:
            return node_agent_map[span_name]
        if span_name in node_agent_map.values():
            return span_name

    return None


def _resolve_via_node_map(name: str, node_agent_map: dict[str, str] | None) -> str:
    """Map a node name to its full agent_name via the registry mapping.

    If the name is already a full agent_name (present as a value in the map),
    return it as-is.  Otherwise look it up as a key (node name or short name).
    """
    if not node_agent_map:
        return name
    # Direct key lookup (e.g. 'researcher_1' -> 'researcher_1_agent')
    if name in node_agent_map:
        return node_agent_map[name]
    # Already a full agent_name — return as-is
    if name in node_agent_map.values():
        return name
    return name


def _extract_tool_name(span: dict[str, Any]) -> str | None:
    """Extract tool name from span."""
    oi = span.get("openinference", {})
    if oi.get("tool_name"):
        return oi["tool_name"]
    attrs = span.get("attributes", {})
    return attrs.get("tool.name") or attrs.get("tool_name")


def _build_node_to_agent_map(trace_data: dict[str, Any]) -> dict[str, str]:
    """Build node_name -> agent_name mapping from the agents_registry.

    LangGraph spans use short node names (e.g. 'researcher_1') while
    the agents_registry uses full agent names (e.g. 'researcher_1_agent').
    This mapping allows the parser to resolve both.
    """
    agents = trace_data.get("agents_registry", {}).get("agents", [])
    mapping: dict[str, str] = {}
    for agent in agents:
        agent_name = agent.get("agent_name", "")
        node_name = agent.get("node_name", "")
        if agent_name and node_name:
            mapping[node_name] = agent_name
        # Also map agent_name without the _agent suffix for spans that
        # use a shortened name derived from agent_name itself.
        if agent_name.endswith("_agent"):
            short = agent_name[:-6]
            if short not in mapping:
                mapping[short] = agent_name
    return mapping


def _build_span_agent_map(agents_traces_path: Path | None) -> dict[str, str]:
    """Build span_id -> agent_name mapping from agents layer traces."""
    if agents_traces_path is None or not agents_traces_path.exists():
        return {}
    try:
        data = json.loads(agents_traces_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}

    mapping: dict[str, str] = {}
    cross_link = data.get("cross_link_index", {})
    for span_id, info in cross_link.items():
        if isinstance(info, dict) and info.get("agent"):
            mapping[span_id] = info["agent"]

    # Also build from invocations
    for session in data.get("sessions", []):
        for inv in session.get("invocations", []):
            if inv.get("span_id") and inv.get("agent_name"):
                mapping[inv["span_id"]] = inv["agent_name"]

    return mapping


def _resolve_agent_for_child_spans(spans: list[dict], span_agent_map: dict[str, str]) -> None:
    """Walk parent chains so that LLM/TOOL spans inherit agent attribution from CHAIN parents."""
    span_index: dict[str, dict] = {}
    for span in spans:
        sid = span.get("span_id", "")
        if sid:
            span_index[sid] = span

    for span in spans:
        if span.get("_resolved_agent"):
            continue
        # Walk up parent chain
        current = span
        visited = set()
        while current:
            parent_id = current.get("parent_span_id")
            if not parent_id or parent_id in visited:
                break
            visited.add(parent_id)
            parent = span_index.get(parent_id)
            if not parent:
                break
            if parent.get("_resolved_agent"):
                span["_resolved_agent"] = parent["_resolved_agent"]
                break
            current = parent


class PerformanceLayerParser:
    """Extract performance data from raw trace JSON."""

    def parse_file(self, trace_path: str | Path) -> PerformanceLayerResult:
        """Parse a trace JSON file and return a PerformanceLayerResult."""
        path = Path(trace_path)
        data = json.loads(path.read_text(encoding="utf-8"))
        return self.parse(data, trace_path=path)

    def parse(
        self,
        trace_data: dict[str, Any],
        *,
        trace_path: Path | None = None,
        agents_traces_path: Path | None = None,
        runtime_monitoring: dict[str, Any] | None = None,
    ) -> PerformanceLayerResult:
        """Parse trace data dict and return a PerformanceLayerResult."""
        framework_name = (
            trace_data.get("framework_name")
            or trace_data.get("agents_registry", {}).get("framework_name", "")
        )

        # Build cross-layer span-agent mapping
        span_agent_map = _build_span_agent_map(agents_traces_path)

        # Build node_name -> agent_name mapping from agents_registry
        node_agent_map = _build_node_to_agent_map(trace_data)

        sessions_raw = trace_data.get("sessions", [])
        if not sessions_raw and trace_data.get("spans"):
            # Synthesize a session from top-level spans
            spans = trace_data.get("spans", [])
            # Calculate duration if possible
            def _parse_ts(ts):
                if not isinstance(ts, str): return 0.0
                from datetime import datetime
                try: return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp() * 1000.0
                except Exception: return 0.0
            
            start_times = [s for s in (_parse_ts(sp.get("start_time")) for sp in spans) if s > 0.0]
            end_times = [s for s in (_parse_ts(sp.get("end_time")) for sp in spans) if s > 0.0]
            
            s_start = min(start_times) if start_times else 0.0
            s_end = max(end_times) if end_times else 0.0
            s_dur = s_end - s_start if s_end > s_start else 0.0
            
            sessions_raw = [{
                "session_id": "session_0", 
                "spans": spans,
                "duration_ms": s_dur,
            }]

        sessions: list[SessionPerformance] = []

        for session_data in sessions_raw:
            session = self._parse_session(session_data, span_agent_map, node_agent_map)
            sessions.append(session)

        total_duration = sum(s.total_duration_ms for s in sessions) if sessions else 0.0

        return PerformanceLayerResult(
            framework_name=framework_name,
            sessions=sessions,
            total_duration_ms=total_duration,
            runtime_monitoring=runtime_monitoring,
        )

    def _parse_session(
        self,
        session_data: dict[str, Any],
        span_agent_map: dict[str, str],
        node_agent_map: dict[str, str],
    ) -> SessionPerformance:
        """Parse a single session's spans into performance data."""
        spans = session_data.get("spans", [])
        session_id = session_data.get("session_id", "unknown")
        session_start = session_data.get("start_time")
        session_end = session_data.get("end_time")
        session_duration = session_data.get("duration_ms", 0.0) or 0.0

        # Phase 1: Extract span timings
        span_timings: list[SpanTiming] = []
        for span in spans:
            st = self._extract_span_timing(span, span_agent_map, node_agent_map)
            span_timings.append(st)

        # Phase 2: Resolve agent attribution via parent chain walking
        # Mark resolved agents on the raw span dicts
        for span, st in zip(spans, span_timings):
            if st.agent_name:
                span["_resolved_agent"] = st.agent_name
        _resolve_agent_for_child_spans(spans, span_agent_map)
        # Update SpanTiming with resolved agents
        for span, st in zip(spans, span_timings):
            if st.agent_name is None and span.get("_resolved_agent"):
                st.agent_name = span["_resolved_agent"]

        # Phase 3: Aggregate per-agent (skip unattributed framework-level spans)
        agent_spans: dict[str, list[SpanTiming]] = {}
        for st in span_timings:
            if st.agent_name is None:
                continue  # Skip framework-level spans with no agent attribution
            agent_spans.setdefault(st.agent_name, []).append(st)

        agent_perfs: dict[str, AgentPerformance] = {}
        for agent_name, agent_st_list in agent_spans.items():
            agent_perfs[agent_name] = self._aggregate_agent(agent_name, agent_st_list)

        # Phase 4: Aggregate per-tool
        tool_spans: dict[str, list[SpanTiming]] = {}
        for st in span_timings:
            if st.tool_name:
                tool_spans.setdefault(st.tool_name, []).append(st)

        tool_perfs: dict[str, ToolPerformance] = {}
        for tool_name, tool_st_list in tool_spans.items():
            tool_perfs[tool_name] = self._aggregate_tool(tool_name, tool_st_list)

        # Phase 5: Session totals
        total_prompt = sum(a.total_tokens_prompt for a in agent_perfs.values())
        total_completion = sum(a.total_tokens_completion for a in agent_perfs.values())
        total_tokens = sum(a.total_tokens_total for a in agent_perfs.values())
        total_llm = sum(a.llm_calls for a in agent_perfs.values())
        total_tools = sum(a.tool_calls for a in agent_perfs.values())

        return SessionPerformance(
            session_id=session_id,
            total_duration_ms=session_duration,
            agent_performances=agent_perfs,
            tool_performances=tool_perfs,
            span_timings=span_timings,
            total_tokens_prompt=total_prompt,
            total_tokens_completion=total_completion,
            total_tokens_total=total_tokens,
            total_llm_calls=total_llm,
            total_tool_calls=total_tools,
            start_time=session_start,
            end_time=session_end,
        )

    def _extract_span_timing(
        self,
        span: dict[str, Any],
        span_agent_map: dict[str, str],
        node_agent_map: dict[str, str],
    ) -> SpanTiming:
        """Extract a SpanTiming from a raw span dict."""
        oi = span.get("openinference", {})
        attrs = span.get("attributes", {})

        span_kind = _extract_span_kind(span)
        agent_name = _extract_agent_name(span, span_agent_map, node_agent_map)
        tool_name = _extract_tool_name(span) if span_kind == "TOOL" else None

        # Token counts
        token_prompt = oi.get("llm_token_count_prompt")
        token_completion = oi.get("llm_token_count_completion")
        token_total = oi.get("llm_token_count_total")
        token_reasoning = attrs.get("llm.token_count.completion_details.reasoning")
        if token_prompt is not None:
            token_prompt = int(token_prompt)
        if token_completion is not None:
            token_completion = int(token_completion)
        if token_total is not None:
            token_total = int(token_total)
        if token_reasoning is not None:
            token_reasoning = int(token_reasoning)

        # If agent_name matches a known agent, also treat as CHAIN for agent spans
        # whose kind was detected as something else but that represent an agent node
        name = span.get("name", "")
        if agent_name and agent_name == name and span_kind == "CHAIN":
            pass  # already correct
        elif agent_name and span_kind == "LLM":
            pass  # LLM call attributed to agent
        elif tool_name:
            span_kind = "TOOL"

        return SpanTiming(
            span_id=span.get("span_id", ""),
            span_name=name,
            span_kind=span_kind,
            start_time=span.get("start_time"),
            end_time=span.get("end_time"),
            duration_ms=span.get("duration_ms"),
            agent_name=agent_name,
            tool_name=tool_name,
            model_name=oi.get("llm_model_name"),
            token_prompt=token_prompt,
            token_completion=token_completion,
            token_total=token_total,
            token_reasoning=token_reasoning,
            status=span.get("status", "OK"),
            parent_span_id=span.get("parent_span_id"),
        )

    def _aggregate_agent(self, agent_name: str, spans: list[SpanTiming]) -> AgentPerformance:
        """Aggregate SpanTiming list into an AgentPerformance."""
        durations = [s.duration_ms for s in spans if s.duration_ms is not None]
        durations_sorted = sorted(durations)

        llm_spans = [s for s in spans if s.span_kind == "LLM"]
        tool_spans = [s for s in spans if s.span_kind == "TOOL"]
        models = sorted(set(s.model_name for s in llm_spans if s.model_name))

        return AgentPerformance(
            agent_name=agent_name,
            invocations=len([s for s in spans if s.span_kind == "CHAIN"]),
            total_duration_ms=sum(durations) if durations else 0.0,
            avg_duration_ms=sum(durations) / len(durations) if durations else None,
            min_duration_ms=durations_sorted[0] if durations_sorted else None,
            max_duration_ms=durations_sorted[-1] if durations_sorted else None,
            p50_duration_ms=_percentile(durations_sorted, 50),
            p95_duration_ms=_percentile(durations_sorted, 95),
            total_tokens_prompt=sum(s.token_prompt for s in llm_spans if s.token_prompt),
            total_tokens_completion=sum(s.token_completion for s in llm_spans if s.token_completion),
            total_tokens_total=sum(s.token_total for s in llm_spans if s.token_total),
            total_tokens_reasoning=sum(s.token_reasoning for s in llm_spans if s.token_reasoning),
            llm_calls=len(llm_spans),
            tool_calls=len(tool_spans),
            models_used=models,
        )

    def _aggregate_tool(self, tool_name: str, spans: list[SpanTiming]) -> ToolPerformance:
        """Aggregate SpanTiming list into a ToolPerformance."""
        durations = [s.duration_ms for s in spans if s.duration_ms is not None]
        durations_sorted = sorted(durations)
        success = sum(1 for s in spans if s.status == "OK")
        failure = sum(1 for s in spans if s.status == "ERROR")
        agents = sorted(set(s.agent_name for s in spans if s.agent_name))

        return ToolPerformance(
            tool_name=tool_name,
            invocations=len(spans),
            total_duration_ms=sum(durations) if durations else 0.0,
            avg_duration_ms=sum(durations) / len(durations) if durations else None,
            min_duration_ms=durations_sorted[0] if durations_sorted else None,
            max_duration_ms=durations_sorted[-1] if durations_sorted else None,
            success_count=success,
            failure_count=failure,
            calling_agents=agents,
        )
