"""
Tool Layer Parser (Layer 3 -- Execution View)

Reads the raw trace JSON and reconstructs every tool invocation:
  1. Tool profiles from tools_registry
  2. Per-session: ordered tool calls with arguments, results, timing
  3. Per-agent private knowledge (accumulated tool results)

Only extracts tool-execution data.
Does NOT extract coordination / workflow / decision-making data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from layers.tools.models import (
    ToolProfile,
    ToolInvocation,
    AgentPrivateKnowledge,
    SessionToolView,
    ToolLayerResult,
)


class ToolLayerParser:
    """Parses a MASEF trace JSON and returns a ToolLayerResult."""

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def parse_file(self, path: str | Path) -> ToolLayerResult:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        return self.parse(raw)

    def parse(self, raw: dict[str, Any]) -> ToolLayerResult:
        result = ToolLayerResult(
            framework_name=raw.get("agents_registry", {}).get("framework_name", ""),
            export_time=raw.get("export_time", ""),
        )

        self._parse_tool_profiles(raw, result)
        node_to_agent = self._build_node_map(raw)

        for raw_session in raw.get("sessions", []):
            session_view = self._parse_session(raw_session, result, node_to_agent)
            result.sessions.append(session_view)

        # Aggregate totals
        result.total_tool_calls = sum(s.total_tool_calls for s in result.sessions)
        result.total_tool_time_ms = sum(s.total_tool_time_ms for s in result.sessions)
        
        # Recalculate true invocation counts based on deduplicated calls
        for profile in result.tool_profiles.values():
            profile.invocation_count = 0

        for s in result.sessions:
            for inv in s.tool_invocations:
                if inv.tool_name in result.tool_profiles:
                    result.tool_profiles[inv.tool_name].invocation_count += 1
                if inv.llm_prompt_tokens:
                    result.total_prompt_tokens += inv.llm_prompt_tokens
                if inv.llm_completion_tokens:
                    result.total_completion_tokens += inv.llm_completion_tokens
                if inv.llm_total_tokens:
                    result.total_tokens += inv.llm_total_tokens
                if inv.llm_cost:
                    result.total_cost += inv.llm_cost

        return result

    # -----------------------------------------------------------------
    # Tool Profiles
    # -----------------------------------------------------------------

    def _parse_tool_profiles(self, raw: dict, result: ToolLayerResult) -> None:
        registry = raw.get("tools_registry", {})
        result.total_tools = registry.get("total_tools", 0)

        invoked_count = 0
        for tool_raw in registry.get("tools", []):
            name = tool_raw.get("tool_name") or tool_raw.get("name", "unknown_tool")
            profile = ToolProfile(
                tool_name=name,
                description=tool_raw.get("description", ""),
                parameters=tool_raw.get("parameters", {}),
                bound_to_agents=tool_raw.get("bound_to_agents", []),
                invoked=tool_raw.get("invoked", False),
                invocation_count=tool_raw.get("invocation_count", 0),
            )
            result.tool_profiles[name] = profile
            if profile.invoked:
                invoked_count += 1

        result.total_invoked_tools = invoked_count

    # -----------------------------------------------------------------
    # Session Parsing
    # -----------------------------------------------------------------

    def _parse_session(
        self,
        raw_session: dict,
        result: ToolLayerResult,
        node_to_agent: dict[str, str],
    ) -> SessionToolView:
        spans = raw_session.get("spans", [])

        session = SessionToolView(
            session_id=raw_session.get("session_id", ""),
            trace_id=raw_session.get("trace_id", ""),
        )

        # Build maps we need for linking tool calls to agents
        # 1. span_id -> span (for parent lookups)
        span_map: dict[str, dict] = {}
        for span in spans:
            span_map[span.get("span_id", "")] = span

        # LangGraph + Gemini/OpenInference produce TWO spans per tool call:
        #
        #   Span A  name="search_web"  / "save_research"  (attrs_kind="TOOL")
        #           input_value  = "{'query': '...'}"
        #           output_value = {"type":"tool", ...}
        #
        #   Span B  name="tool:search_web" / "tool:save_research"  (attrs_kind=null)
        #           input_value  = ""  or bare query string         
        #           output_value = "plain result text"              

        # New behaviour: merge the group → use span A's input_value for
        #   arguments AND span B's output_value for the result.  Span B is
        #   still the canonical span (kept in the list); span A is skipped
        #   but its input is injected into span B before it is discarded.
        from datetime import datetime as _dt

        all_tool_spans = [s for s in spans if self._is_tool_span(s)]

        def _tool_name(span: dict) -> str:
            oi = span.get("openinference", {})
            name = (
                oi.get("tool.name")
                or oi.get("tool_name")
                or span.get("name", "").replace("tool:", "", 1)
            )
            return name.strip()

        def _start_ts(span: dict) -> float:
            """Return start_time as a POSIX timestamp for comparison."""
            raw = span.get("start_time", "")
            if not raw:
                return 0.0
            try:
                return _dt.fromisoformat(raw).timestamp()
            except (ValueError, TypeError):
                return 0.0

        def _has_plain_result(span: dict) -> bool:
            """True if the span's output_value is a useful plain-text result
            (not an empty string and not a JSON wrapper like {"type":"tool",...})."""
            out = span.get("openinference", {}).get("output_value", "")
            if not out or not str(out).strip():
                return False
            # LangGraph wrapper output is a JSON dict with "type":"tool"
            try:
                parsed = json.loads(out) if isinstance(out, str) else out
                if isinstance(parsed, dict) and parsed.get("type") == "tool":
                    return False          # wrapper span — not the real result
                if isinstance(parsed, dict) and "data" in parsed and parsed.get("type") == "tool":
                    return False
            except (json.JSONDecodeError, TypeError):
                pass
            return True

        def _has_rich_input(span: dict) -> bool:
            """True if the span's input_value is a non-empty *dict-like* string.

            We only consider input rich when it
            starts with ``{`` (JSON or Python dict literal).
            """
            inp = str(span.get("openinference", {}).get("input_value", "") or "").strip()
            return bool(inp and inp.startswith("{"))

        TIME_WINDOW_S = 0.5          # 500 ms — generous for same-call spans

        skip_span_ids: set[str] = set()
        used: set[str] = set()       # span_ids already assigned to a group

        for i, span_a in enumerate(all_tool_spans):
            sid_a = span_a.get("span_id", "")
            if sid_a in used:
                continue
            name_a = _tool_name(span_a)
            ts_a = _start_ts(span_a)

            # Find all other tool spans that match (same name, close time)
            group = [span_a]
            for j in range(i + 1, len(all_tool_spans)):
                span_b = all_tool_spans[j]
                sid_b = span_b.get("span_id", "")
                if sid_b in used:
                    continue
                if _tool_name(span_b) != name_a:
                    continue
                if abs(_start_ts(span_b) - ts_a) > TIME_WINDOW_S:
                    continue
                group.append(span_b)

            if len(group) > 1:
                # Pick the best span: prefer the one with a plain-text result
                best = None
                for s in group:
                    if _has_plain_result(s):
                        best = s
                        break
                if best is None:
                    best = group[0]          # fallback: keep first

                if not _has_rich_input(best):
                    donor = None
                    for s in group:
                        if s is not best and _has_rich_input(s):
                            donor = s
                            break
                    if donor:
                        
                        best.setdefault("openinference", {})
                        best["openinference"]["input_value"] = (
                            donor["openinference"].get("input_value", "")
                        )

                for s in group:
                    sid = s.get("span_id", "")
                    used.add(sid)
                    if sid != best.get("span_id", ""):
                        skip_span_ids.add(sid)
            else:
                used.add(sid_a)

        # 2. Collect all TOOL spans
        #    Support two trace formats:
        #      a) Older: attributes["openinference.span.kind"] == "TOOL"
        #      b) Newer: name starts with "tool:" or openinference.tool_name exists
        tool_spans = [
            s for s in spans
            if self._is_tool_span(s) and s.get("span_id") not in skip_span_ids
        ]

        # 3. Collect LLM spans that triggered tool calls
        #    Map: tool_call_id -> LLM span info
        llm_tool_calls: dict[str, dict] = {}
        for span in spans:
            if not self._is_llm_span(span):
                continue
            oi = span.get("openinference", {})
            raw_output = oi.get("output_value", "")
            if not raw_output:
                continue
            try:
                parsed = json.loads(raw_output) if isinstance(raw_output, str) else raw_output
            except (json.JSONDecodeError, TypeError):
                continue
            # Extract tool_calls from the LLM generation
            self._extract_llm_tool_calls(parsed, span, llm_tool_calls)
            # Also check flat attributes for tool call info
            self._extract_llm_tool_calls_from_attrs(span, llm_tool_calls)

        # 4. Parse each TOOL span into a ToolInvocation
        invocation_counter = 0
        for span in tool_spans:
            invocation_counter += 1
            inv = self._parse_tool_span(
                span, span_map, node_to_agent, llm_tool_calls, invocation_counter
            )
            session.tool_invocations.append(inv)

            # Accumulate per-agent knowledge
            agent = inv.calling_agent
            if agent not in session.agent_knowledge:
                session.agent_knowledge[agent] = AgentPrivateKnowledge(agent_name=agent)
            session.agent_knowledge[agent].tool_results.append(inv)

        # Sort by start_time
        session.tool_invocations.sort(key=lambda inv: inv.start_time or "")

        # Aggregates
        session.total_tool_calls = len(session.tool_invocations)
        session.successful_tool_calls = sum(
            1 for inv in session.tool_invocations if inv.status == "success"
        )
        session.failed_tool_calls = sum(
            1 for inv in session.tool_invocations if inv.status == "error"
        )
        session.total_tool_time_ms = sum(
            inv.duration_ms or 0.0 for inv in session.tool_invocations
        )

        return session

    # -----------------------------------------------------------------
    # Tool Span Parsing
    # -----------------------------------------------------------------

    def _parse_tool_span(
        self,
        span: dict,
        span_map: dict[str, dict],
        node_to_agent: dict[str, str],
        llm_tool_calls: dict[str, dict],
        counter: int,
    ) -> ToolInvocation:
        oi = span.get("openinference", {})
        attrs = span.get("attributes", {})
        meta = self._get_metadata(span)

        tool_name = oi.get("tool_name") or span.get("name", "unknown_tool")
        # Strip "tool:" prefix if present (newer format: name = "tool:search_web")
        if tool_name.startswith("tool:"):
            tool_name = tool_name[5:]
        raw_input = oi.get("input_value", "")
        raw_output = oi.get("output_value", "")

        # Parse input arguments
        arguments = self._parse_tool_arguments(raw_input)

        # Parse output result and status
        result_str, status = self._parse_tool_result(raw_output)

        # Resolve calling agent from metadata
        calling_agent = self._resolve_calling_agent(span, span_map, node_to_agent, meta)

        # Extract tool_call_id from the output JSON
        tool_call_id = self._extract_tool_call_id(raw_output)

        # Get LLM context if available
        llm_info = llm_tool_calls.get(tool_call_id, {})

        # Get step from metadata
        step = (
            meta.get("langgraph_step")
            or meta.get("step")
            or meta.get("workflow_step")
        )

        return ToolInvocation(
            invocation_id=tool_call_id or f"tool-{counter}",
            tool_name=tool_name,
            calling_agent=calling_agent or "unknown",
            arguments=arguments,
            result=result_str,
            status=status,
            start_time=span.get("start_time"),
            end_time=span.get("end_time"),
            duration_ms=span.get("duration_ms"),
            llm_prompt_tokens=llm_info.get("prompt_tokens"),
            llm_completion_tokens=llm_info.get("completion_tokens"),
            llm_total_tokens=llm_info.get("total_tokens"),
            llm_cost=llm_info.get("cost"),
            llm_model=llm_info.get("model"),
            span_id=span.get("span_id"),
            parent_span_id=span.get("parent_span_id"),
            session_id=attrs.get("session.id"),
            raw_input=raw_input if isinstance(raw_input, str) else json.dumps(raw_input),
            raw_output=raw_output if isinstance(raw_output, str) else json.dumps(raw_output),
            step=step,
        )

    # -----------------------------------------------------------------
    # Span Classification Helpers
    # -----------------------------------------------------------------

    @staticmethod
    def _is_tool_span(span: dict) -> bool:
        """Detect tool spans across trace formats.

        Format A (older exporter): attributes["openinference.span.kind"] == "TOOL"
        Format B (newer exporter): name starts with "tool:" AND/OR
                                   openinference.tool_name exists
        """
        attrs = span.get("attributes", {})
        # Format A
        if attrs.get("openinference.span.kind") == "TOOL":
            return True
        # Format B — name prefix
        name = span.get("name", "")
        if name.startswith("tool:"):
            return True
        # Format B — openinference.tool_name present (and not an agent span)
        oi = span.get("openinference", {})
        if oi.get("tool_name") and name.startswith("tool:"):
            return True
        return False

    @staticmethod
    def _is_llm_span(span: dict) -> bool:
        """Detect LLM spans across trace formats.

        Format A (older exporter): attributes["openinference.span.kind"] == "LLM"
        Format B (newer exporter): name contains "ChatOpenAI" or "llm" or
                                   openinference has llm_model_name
        """
        attrs = span.get("attributes", {})
        if attrs.get("openinference.span.kind") == "LLM":
            return True
        oi = span.get("openinference", {})
        if oi.get("llm_model_name"):
            return True
        name = span.get("name", "").lower()
        if "chatopenai" in name or "chatanthropic" in name or name == "llm":
            return True
        return False

    # -----------------------------------------------------------------
    # Parsing Helpers
    # -----------------------------------------------------------------

    @staticmethod
    def _parse_tool_arguments(raw_input: str) -> dict:
        """Parse tool input into a dict of arguments."""
        if not raw_input:
            return {}
        try:
            parsed = json.loads(raw_input) if isinstance(raw_input, str) else raw_input
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, TypeError):
            pass
        try:
            import ast
            parsed = ast.literal_eval(raw_input)
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, SyntaxError):
            pass
        return {"_raw_value": raw_input}

    @staticmethod
    def _parse_tool_result(raw_output: str) -> tuple[str, str]:
        """Parse the tool output, returning (result_text, status)."""
        if not raw_output:
            return "", "error"
        try:
            parsed = json.loads(raw_output) if isinstance(raw_output, str) else raw_output
            if isinstance(parsed, dict):
                content = parsed.get("content", "")
                status = parsed.get("status", "success")
                return content, status
        except (json.JSONDecodeError, TypeError):
            pass
        # Plain string result — check for error keywords
        lower = raw_output.lower()
        if "error" in lower or "exception" in lower or "traceback" in lower:
            return raw_output, "error"
        return raw_output, "success"

    @staticmethod
    def _extract_tool_call_id(raw_output: str) -> Optional[str]:
        """Extract tool_call_id from the tool output JSON."""
        if not raw_output:
            return None
        try:
            parsed = json.loads(raw_output) if isinstance(raw_output, str) else raw_output
            if isinstance(parsed, dict):
                return parsed.get("tool_call_id")
        except (json.JSONDecodeError, TypeError):
            pass
        return None

    def _resolve_calling_agent(
        self,
        span: dict,
        span_map: dict[str, dict],
        node_to_agent: dict[str, str],
        meta: dict,
    ) -> Optional[str]:
        """Determine which agent initiated this tool call.

        Strategy:
        1. Check metadata for langgraph_node (e.g. "billing_tools" -> billing -> billing_agent)
        2. Walk up parent spans to find the owning agent by:
           a) metadata node name mapping
           b) parent span name matching an agent node_name or agent_name
        """
        # Strategy 1: node from metadata
        node_name = (
            meta.get("langgraph_node")
            or meta.get("node")
            or meta.get("agent_node")
            or ""
        )
        if node_name:
            # Strip _tools suffix to find owning agent
            base = node_name.replace("_tools", "")
            if base in node_to_agent:
                return node_to_agent[base]
            if node_name in node_to_agent:
                return node_to_agent[node_name]

        # Build a reverse lookup: agent_name -> agent_name  (for direct name matches)
        agent_names = set(node_to_agent.values())

        # Strategy 2: walk parent chain
        parent_id = span.get("parent_span_id")
        visited = set()
        while parent_id and parent_id not in visited:
            visited.add(parent_id)
            parent = span_map.get(parent_id)
            if not parent:
                break

            # Check parent metadata for node name
            parent_meta = self._get_metadata(parent)
            parent_node = (
                parent_meta.get("langgraph_node")
                or parent_meta.get("node")
                or parent_meta.get("agent_node")
                or ""
            )
            if parent_node:
                base = parent_node.replace("_tools", "")
                if base in node_to_agent:
                    return node_to_agent[base]
                if parent_node in node_to_agent:
                    return node_to_agent[parent_node]

            # Newer format: parent span name IS the agent node_name
            parent_name = parent.get("name", "")
            if parent_name in node_to_agent:
                return node_to_agent[parent_name]
            # Or the parent name IS the agent_name directly
            if parent_name in agent_names:
                return parent_name

            parent_id = parent.get("parent_span_id")

        return None

    def _extract_llm_tool_calls(
        self,
        parsed: Any,
        span: dict,
        llm_tool_calls: dict[str, dict],
    ) -> None:
        """Extract tool_call_id -> LLM info from a parsed LLM output."""
        oi = span.get("openinference", {})
        generations = []
        if isinstance(parsed, dict):
            generations = parsed.get("generations", [[]])
            if generations and isinstance(generations[0], list):
                generations = generations[0]

        for gen in generations:
            if not isinstance(gen, dict):
                continue
            msg = gen.get("message", {})
            if not isinstance(msg, dict):
                continue
            kwargs = msg.get("kwargs", {})
            tcs = kwargs.get("tool_calls", [])
            # Also check additional_kwargs
            if not tcs:
                ak = kwargs.get("additional_kwargs", {})
                tcs = ak.get("tool_calls", [])
            for tc in tcs:
                tc_id = tc.get("id")
                if tc_id:
                    llm_tool_calls[tc_id] = {
                        "prompt_tokens": oi.get("llm_token_count_prompt"),
                        "completion_tokens": oi.get("llm_token_count_completion"),
                        "total_tokens": oi.get("llm_token_count_total"),
                        "model": oi.get("llm_model_name"),
                        "cost": self._extract_cost(span),
                    }

    def _extract_llm_tool_calls_from_attrs(
        self, span: dict, llm_tool_calls: dict[str, dict]
    ) -> None:
        """Extract tool_call_ids from flat span attributes."""
        attrs = span.get("attributes", {})
        oi = span.get("openinference", {})
        # Scan for keys like llm.output_messages.0.message.tool_calls.0.tool_call.id
        for key, value in attrs.items():
            if "tool_call.id" in key and isinstance(value, str):
                if value not in llm_tool_calls:
                    llm_tool_calls[value] = {
                        "prompt_tokens": oi.get("llm_token_count_prompt"),
                        "completion_tokens": oi.get("llm_token_count_completion"),
                        "total_tokens": oi.get("llm_token_count_total"),
                        "model": oi.get("llm_model_name"),
                        "cost": self._extract_cost(span),
                    }

    @staticmethod
    def _extract_cost(span: dict) -> Optional[float]:
        """Extract LLM cost from the span output."""
        raw_output = span.get("openinference", {}).get("output_value", "")
        if not raw_output:
            return None
        try:
            parsed = json.loads(raw_output) if isinstance(raw_output, str) else raw_output
            if isinstance(parsed, dict):
                llm_output = parsed.get("llm_output", {})
                if isinstance(llm_output, dict):
                    usage = llm_output.get("token_usage", {})
                    if isinstance(usage, dict):
                        return usage.get("cost")
        except (json.JSONDecodeError, TypeError):
            pass
        return None

    @staticmethod
    def _build_node_map(raw: dict) -> dict[str, str]:
        """Map framework_node -> agent_name from the agents registry."""
        mapping: dict[str, str] = {}
        for agent_raw in raw.get("agents_registry", {}).get("agents", []):
            node = agent_raw.get("node_name", "")
            name = agent_raw.get("agent_name", "")
            if node and name:
                mapping[node] = name
        return mapping

    @staticmethod
    def _get_metadata(span: dict) -> dict:
        meta_str = span.get("attributes", {}).get("metadata", "{}")
        try:
            return json.loads(meta_str) if isinstance(meta_str, str) else meta_str
        except (json.JSONDecodeError, TypeError):
            return {}
