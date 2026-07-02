"""
Artifact Layer Parser (Layer 4 — Artifact View)

Reads the raw trace JSON and extracts agent/tool I/O interactions
for downstream fact extraction and hallucination analysis.

  1. Detects trace format (OpenTelemetry or custom MAS)
  2. Per-session: extracts ordered tool calls and agent responses
  3. Cleans and deduplicates interactions
  4. Separates thinking/reasoning from final output
  5. Returns a structured ArtifactLayerResult

Only extracts interaction I/O data relevant to fact analysis.
Does NOT extract coordination, handoff, or token-level details.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, List, Optional

from layers.artifact.models import (
    ArtifactInteraction,
    SessionArtifactView,
    ArtifactLayerResult,
)


# Patterns indicating internal routing / graph machinery — not real agent output
_ROUTING_PATTERNS = (
    "Send(node=",
    "__pregel_",
    "branch:to:",
)

# Span names that represent internal LangGraph plumbing, not agents
_INTERNAL_CHAIN_NAMES = {
    "fan_out_to_researchers",
    "fan_out",
    "route",
    "should_continue",
    "check_approval",
    "decide_next",
}


class ArtifactLayerParser:
    """Parses a MASEF trace JSON and returns an ArtifactLayerResult."""

    def __init__(
        self,
        exclude_sources: Optional[list[str]] = None,
        min_tool_output_len: int = 1,
        min_agent_output_len: int = 1,
        capture_all: bool = True,
    ):
        if exclude_sources is None:
            self.exclude_sources = {
                "LangGraph", "__start__", "__end__", "StateGraph",
            }
        else:
            self.exclude_sources = set(exclude_sources)

        self.min_tool_output_len = min_tool_output_len
        self.min_agent_output_len = min_agent_output_len
        self.always_include_short = {"true", "false", "ok", "error", "success", "failed"}
        self.capture_all = capture_all

        # Populated at parse()-time directly from the trace JSON
        self.agent_names: set[str] = set()
        self.tool_names: set[str] = set()

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def parse_file(self, path: str | Path) -> ArtifactLayerResult:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        return self.parse(raw)

    def parse(self, raw: dict[str, Any]) -> ArtifactLayerResult:
        # Build registry sets directly from the trace JSON
        self.agent_names = {
            a["agent_name"]
            for a in raw.get("agents", [])
            if a.get("agent_name")
        }
        self.agent_names |= {
            a["node_name"]
            for a in raw.get("agents_registry", {}).get("agents", [])
            if a.get("node_name")
        }

        self.tool_names = {
            t["tool_name"]
            for t in raw.get("tools", [])
            if t.get("tool_name")
        }
        self.tool_names |= {
            t["tool_name"]
            for t in raw.get("tools_registry", {}).get("tools", [])
            if t.get("tool_name")
        }

        trace_format = self._detect_format(raw)

        result = ArtifactLayerResult(
            framework_name=raw.get("agents_registry", {}).get("framework_name", ""),
            export_time=raw.get("export_time", ""),
            trace_format=trace_format,
            task_description=raw.get("task", {}).get("description", ""),
        )

        # Extract system prompts from agent registry
        registry_agents = raw.get("agents", []) or raw.get("agents_registry", {}).get("agents", [])
        for a in registry_agents:
            name = a.get("agent_name") or a.get("node_name")
            sys_p = a.get("system_prompt")
            if name and sys_p:
                result.system_prompts[name] = sys_p

        if trace_format == "otel":
            self._parse_otel(raw, result)
        else:
            self._parse_mas(raw, result)

        # Aggregate totals across sessions
        result.total_sessions = len(result.sessions)
        result.total_interactions = sum(s.total_interactions for s in result.sessions)
        result.total_tool_interactions = sum(s.tool_interactions for s in result.sessions)
        result.total_agent_interactions = sum(s.agent_interactions for s in result.sessions)

        # Fallback for task_description if not provided in trace metadata
        if not result.task_description and result.sessions:
            first_query = result.sessions[0].input_query
            if first_query:
                if isinstance(first_query, str):
                    try:
                        # Sometimes input_query is a JSON string of messages, fallback to raw if not
                        parsed = json.loads(first_query)
                        if isinstance(parsed, dict) and "messages" in parsed:
                            msgs = parsed["messages"]
                            if msgs and isinstance(msgs[0], dict) and "data" in msgs[0]:
                                result.task_description = msgs[0]["data"].get("content", str(first_query))
                            else:
                                result.task_description = str(first_query)
                        else:
                            result.task_description = str(first_query)
                    except json.JSONDecodeError:
                        result.task_description = str(first_query)
                else:
                    result.task_description = str(first_query)

        return result

    # -----------------------------------------------------------------
    # OpenTelemetry / OpenInference format
    # -----------------------------------------------------------------

    def _parse_otel(self, raw: dict, result: ArtifactLayerResult) -> None:
        for raw_session in raw.get("sessions", []):
            session = self._parse_otel_session(raw_session, result)
            result.sessions.append(session)

    def _parse_otel_session(self, raw_session: dict, result: ArtifactLayerResult) -> SessionArtifactView:
        spans = raw_session.get("spans", [])

        # Temporal sorting
        spans.sort(key=lambda x: x.get("start_time", ""))

        # Build span index
        span_index: dict[str, dict] = {}
        for span in spans:
            sid = span.get("span_id", "")
            if sid:
                span_index[sid] = span

        root = self._find_root_span(spans)
        root_oi = root.get("openinference", {}) if root else {}

        session_id = raw_session.get("session_id", "")
        trace_id = raw_session.get("trace_id", "")

        session = SessionArtifactView(
            session_id=session_id,
            trace_id=trace_id,
            input_query=root_oi.get("input_value"),
            final_output=root_oi.get("output_value"),
            start_time=root.get("start_time") if root else None,
            end_time=root.get("end_time") if root else None,
            duration_ms=root.get("duration_ms") if root else None,
        )

        entries: list[ArtifactInteraction] = []
        step = 0
        recent_tool_outputs: list[str] = []

        # ── Pre-compute span relationship maps ──
        # Build children info per parent
        span_children_kinds: dict[str, set[str]] = {}
        span_children_names: dict[str, set[str]] = {}
        # Map: parent_span_id → list of (span_name, span_kind, span_id)
        parent_to_children: dict[str, list[tuple[str, str, str]]] = {}

        for s in spans:
            p_id = s.get("parent_span_id")
            if p_id:
                s_name = s.get("name", "")
                s_kind = self._infer_span_kind(s)
                span_children_kinds.setdefault(p_id, set()).add(s_kind)
                span_children_names.setdefault(p_id, set()).add(s_name)
                parent_to_children.setdefault(p_id, []).append((s_name, s_kind, s.get("span_id", "")))

        # ── Build set of span_ids to SKIP (duplicate siblings) ──
        skip_span_ids: set[str] = set()

        # For each parent, if it has BOTH ChatGoogleGenerativeAI and
        # GenerateContent children, skip the ChatGoogleGenerativeAI one
        # (its output_value is a raw LLMResult JSON blob).
        for p_id, children in parent_to_children.items():
            child_names = {c[0] for c in children}
            has_chat_google = "ChatGoogleGenerativeAI" in child_names
            has_generate = "GenerateContent" in child_names
            has_llm_invoke = "llm_invoke" in child_names

            if has_chat_google and (has_generate or has_llm_invoke):
                # Skip ChatGoogleGenerativeAI — prefer GenerateContent / llm_invoke
                for c_name, c_kind, c_id in children:
                    if c_name == "ChatGoogleGenerativeAI":
                        skip_span_ids.add(c_id)

            # Also: if parent has both named tool span (tool:X) and plain
            # tool span (X), skip the plain one to avoid duplicates
            tool_children = [(c_name, c_id) for c_name, c_kind, c_id in children if c_kind == "TOOL"]
            prefixed = {c_name for c_name, _ in tool_children if c_name.startswith("tool:")}
            for c_name, c_id in tool_children:
                if not c_name.startswith("tool:") and f"tool:{c_name}" in prefixed:
                    skip_span_ids.add(c_id)

        explicit_chain_names: set[str] = {
            s.get("name", "")
            for s in spans
            if s.get("attributes", {}).get("openinference.span.kind", "") == "CHAIN"
        }

        agents_seen: set[str] = set()

        for span in spans:
            span_id = span.get("span_id", "")

            # Skip pre-identified duplicates
            if span_id in skip_span_ids:
                continue

            openinf = span.get("openinference", {})
            attrs = span.get("attributes", {})
            span_kind = self._infer_span_kind(span, explicit_chain_names)
            span_name = span.get("name", "")
            parent_span_id = span.get("parent_span_id", "")

            if span_kind == "TOOL":
                interaction = self._parse_tool_span_otel(
                    span, openinf, attrs, span_id, parent_span_id,
                    session_id, trace_id, span_index,
                )
                if interaction:
                    step += 1
                    interaction.step = step
                    entries.append(interaction)
                    tc_out = f"Tool Result ({interaction.source}): {interaction.output_text}"
                    if tc_out not in recent_tool_outputs:
                        recent_tool_outputs.append(tc_out)

            elif span_kind == "LLM":
                # DEDUPLICATION: GenerateContent with a sibling
                # ChatGoogleGenerativeAI is already handled above via
                # skip_span_ids. But also check parent-child:
                if span_name == "GenerateContent":
                    siblings = span_children_names.get(parent_span_id, set())
                    if "ChatGoogleGenerativeAI" in siblings or "llm_invoke" in siblings:
                        # ChatGoogleGenerativeAI should already be skipped,
                        # but if not, skip GenerateContent when there's a
                        # higher-level wrapper that was NOT skipped.
                        # Actually we want to KEEP GenerateContent, so only
                        # skip if it truly has a non-skipped sibling.
                        sibling_ids_for_parent = [
                            c_id for c_name, c_kind, c_id in parent_to_children.get(parent_span_id, [])
                            if c_name in ("ChatGoogleGenerativeAI", "llm_invoke") and c_id not in skip_span_ids
                        ]
                        if sibling_ids_for_parent:
                            continue

                interaction = self._parse_llm_span_otel(
                    span, openinf, attrs, span_id, parent_span_id,
                    session_id, trace_id, span_index,
                )
                if interaction:
                    if recent_tool_outputs:
                        interaction.context_tools = list(recent_tool_outputs)
                        recent_tool_outputs.clear()

                    # Inject System Prompt if it's the first time seeing this agent
                    agent_name = interaction.source.split(":", 1)[1] if ":" in interaction.source else interaction.source
                    if agent_name not in agents_seen:
                        sys_p = result.system_prompts.get(agent_name)
                        if sys_p and sys_p not in interaction.input_text:
                            interaction.input_text = f"[SYSTEM PROMPT]\n{sys_p}\n\n[MESSAGES]\n{interaction.input_text}"
                        agents_seen.add(agent_name)

                    step += 1
                    interaction.step = step
                    entries.append(interaction)

            elif span_kind == "CHAIN":
                children_kinds = span_children_kinds.get(span_id, set())
                if "LLM" in children_kinds or "TOOL" in children_kinds:
                    continue

                # Skip internal routing chains
                if span_name in _INTERNAL_CHAIN_NAMES:
                    continue

                interaction = self._parse_chain_span_otel(
                    span, openinf, attrs, span_id, parent_span_id,
                    session_id, trace_id, span_index,
                )
                if interaction:
                    # Filter out internal routing outputs
                    if self._is_routing_output(interaction.output_text):
                        continue

                    step += 1
                    interaction.step = step
                    entries.append(interaction)

        entries = self._dedup_entries(entries)
        session.interactions = entries
        session.total_interactions = len(entries)
        session.tool_interactions = sum(1 for e in entries if e.interaction_type == "tool_call")
        session.agent_interactions = sum(1 for e in entries if e.interaction_type == "agent_response")

        # ── Populate session final_output if not set ──
        if not session.final_output:
            session.final_output = self._find_final_output(entries)

        return session

    # -----------------------------------------------------------------
    # Span parsers
    # -----------------------------------------------------------------

    def _parse_tool_span_otel(
        self, span: dict, openinf: dict, attrs: dict,
        span_id: str, parent_span_id: str, session_id: str, trace_id: str,
        span_index: dict[str, dict] | None = None,
    ) -> Optional[ArtifactInteraction]:
        tool_name = (
            openinf.get("tool_name")
            or attrs.get("tool.name")
            or span.get("name", "unknown_tool")
        )

        # Strip "tool:" prefix from span name if present
        if tool_name.startswith("tool:"):
            tool_name = tool_name[5:]

        if tool_name not in self.tool_names:
            if span_index and parent_span_id:
                resolved = self._resolve_name_via_registry(parent_span_id, span_index, self.tool_names)
                if resolved: tool_name = resolved
                else:
                    resolved_agent = self._resolve_name_via_registry(parent_span_id, span_index, self.agent_names)
                    if resolved_agent: tool_name = resolved_agent

        if self._is_excluded_source(tool_name): return None

        raw_input = openinf.get("input_value", "")
        raw_output = openinf.get("output_value", "")
        if raw_output and str(raw_output).endswith("..."):
            raw_output = attrs.get("tool.output", raw_output)

        inp = self._clean_tool_input(raw_input)
        out = self._clean_tool_output(raw_output)

        if not self.capture_all and (not out or not self._should_include_length(out, self.min_tool_output_len)):
            return None

        return ArtifactInteraction(
            step=0, interaction_type="tool_call", source=f"tool:{tool_name}",
            input_text=inp, output_text=out,
            span_id=span_id, parent_span_id=parent_span_id,
            session_id=session_id, trace_id=trace_id,
        )

    def _parse_llm_span_otel(
        self, span: dict, openinf: dict, attrs: dict,
        span_id: str, parent_span_id: str, session_id: str, trace_id: str,
        span_index: dict[str, dict] | None = None,
    ) -> Optional[ArtifactInteraction]:
        model_name = openinf.get("llm_model_name", "unknown_model")
        agent_name = model_name
        if span_index and parent_span_id:
            resolved = self._resolve_name_via_registry(parent_span_id, span_index, self.agent_names)
            if resolved: agent_name = resolved
            elif model_name not in self.agent_names:
                parent_span = span_index.get(parent_span_id)
                if parent_span:
                    parent_name = parent_span.get("name", "")
                    if parent_name and not self._is_excluded_source(parent_name):
                        agent_name = parent_name

        if self._is_excluded_source(agent_name): return None

        raw_input = openinf.get("input_value", "")
        raw_output = openinf.get("output_value", "")

        inp, raw_msgs = self._clean_llm_input(raw_input)

        # ── Extract output separating thinking from final text ──
        final_text, thinking_text = self._extract_llm_output(raw_output, attrs)

        if not self.capture_all and (not final_text or not self._should_include_length(final_text, self.min_agent_output_len)):
            return None

        return ArtifactInteraction(
            step=0, interaction_type="agent_response", source=f"agent:{agent_name}",
            input_text=inp, output_text=final_text,
            thinking_text=thinking_text or None,
            span_id=span_id, parent_span_id=parent_span_id,
            session_id=session_id, trace_id=trace_id,
            raw_messages=raw_msgs,
        )

    def _parse_chain_span_otel(
        self, span: dict, openinf: dict, attrs: dict,
        span_id: str, parent_span_id: str, session_id: str, trace_id: str,
        span_index: dict[str, dict] | None = None,
    ) -> Optional[ArtifactInteraction]:
        agent_name = openinf.get("agent_name") or span.get("name", "chain")
        if agent_name not in self.agent_names:
            if span_index and parent_span_id:
                resolved = self._resolve_name_via_registry(parent_span_id, span_index, self.agent_names)
                if resolved: agent_name = resolved

        if self._is_excluded_source(agent_name): return None

        inp = self._clean_text(openinf.get("input_value", ""), is_input=True)
        out = self._clean_text(openinf.get("output_value", ""), is_input=False)

        if not self.capture_all and (not out or not self._should_include_length(out, self.min_agent_output_len)):
            return None

        return ArtifactInteraction(
            step=0, interaction_type="agent_response", source=f"agent:{agent_name}",
            input_text=inp, output_text=out,
            span_id=span_id, parent_span_id=parent_span_id,
            session_id=session_id, trace_id=trace_id,
        )

    # -----------------------------------------------------------------
    # Custom MAS format parser
    # -----------------------------------------------------------------

    def _parse_mas(self, raw: dict, result: ArtifactLayerResult) -> None:
        session_id = "mas-session-0"
        trace_id = raw.get("run_id", "")
        session = SessionArtifactView(
            session_id=session_id, trace_id=trace_id,
            input_query=raw.get("task", {}).get("description", ""),
        )
        entries: list[ArtifactInteraction] = []
        step = 0
        recent_tool_outputs: list[str] = []
        spans = raw.get("spans", [])
        spans.sort(key=lambda x: x.get("start_time", ""))
        span_index: dict[str, dict] = {s.get("span_id", ""): s for s in spans if s.get("span_id")}

        for span in spans:
            attrs = span.get("attributes", {})
            span_id = span.get("span_id", "")
            parent_span_id = span.get("parent_span_id", "")

            if span.get("span_kind") == "TOOL":
                tool_name = attrs.get("tool.name", "unknown_tool")
                if tool_name not in self.tool_names and parent_span_id:
                    resolved = self._resolve_name_via_registry(parent_span_id, span_index, self.tool_names)
                    if resolved: tool_name = resolved
                if self._is_excluded_source(tool_name): continue
                inp = self._clean_text(attrs.get("tool.input", ""), is_input=True)
                out = self._clean_text(attrs.get("tool.output", ""), is_input=False)
                if not self.capture_all and not self._should_include_length(out, self.min_tool_output_len): continue
                step += 1
                interaction = ArtifactInteraction(
                    step=step, interaction_type="tool_call", source=f"tool:{tool_name}",
                    input_text=inp, output_text=out,
                    span_id=span_id, parent_span_id=parent_span_id,
                    session_id=session_id, trace_id=trace_id,
                )
                entries.append(interaction)
                tc_out = f"Tool Result ({interaction.source}): {interaction.output_text}"
                if tc_out not in recent_tool_outputs:
                    recent_tool_outputs.append(tc_out)

            elif span.get("span_kind") == "message":
                sender = attrs.get("mas.message.sender", "unknown_agent")
                if sender not in self.agent_names and parent_span_id:
                    resolved = self._resolve_name_via_registry(parent_span_id, span_index, self.agent_names)
                    if resolved: sender = resolved
                if self._is_excluded_source(sender): continue
                content = self._clean_text(attrs.get("mas.message.content", ""), is_input=False)
                if not self.capture_all and not self._should_include_length(content, self.min_agent_output_len): continue
                step += 1
                interaction = ArtifactInteraction(
                    step=step, interaction_type="agent_response", source=f"agent:{sender}",
                    input_text="", output_text=content,
                    span_id=span_id, parent_span_id=parent_span_id,
                    session_id=session_id, trace_id=trace_id,
                )
                if recent_tool_outputs:
                    interaction.context_tools = list(recent_tool_outputs)
                    recent_tool_outputs.clear()
                entries.append(interaction)

        session.interactions = self._dedup_entries(entries)
        result.sessions.append(session)

    # -----------------------------------------------------------------
    # LLM Output Extraction — Thinking vs Final Text
    # -----------------------------------------------------------------

    def _extract_tool_calls_from_attrs(self, attrs: dict) -> str:
        tool_calls: list[dict[str, str]] = []
        for attr_key, attr_val in attrs.items():
            m2 = re.match(
                r"llm\.output_messages\.\d+\.message\.tool_calls\.(\d+)\.tool_call\.function\.(name|arguments)",
                attr_key,
            )
            if m2:
                idx = int(m2.group(1))
                field = m2.group(2)
                while len(tool_calls) <= idx:
                    tool_calls.append({})
                tool_calls[idx][field] = str(attr_val)
        
        tc_summaries = []
        for tc in tool_calls:
            name = tc.get("name", "")
            args = tc.get("arguments", "")
            if name:
                summary = f"[Tool Call: {name}({args})]"
                if summary not in tc_summaries:
                    tc_summaries.append(summary)
        return "\n".join(tc_summaries)

    def _extract_llm_output(self, raw_output: str, attrs: dict) -> tuple[str, str]:
        """Extract (final_text, thinking_text) from an LLM span.

        Strategy (ordered by reliability):
        1. Parse the raw output_value JSON and separate thinking/text parts.
        2. Use structured attributes (llm.output_messages.*.message.contents.*)
           to separate thinking parts from text parts.
        3. Fall back to _clean_text.
        """
        # ── Strategy 1: Parse the raw output_value JSON ──
        if raw_output:
            final, thinking = self._parse_structured_output(raw_output)
            if final or thinking:
                # Only add attribute-based tool calls if the structured
                # output didn't already include them
                if "[Tool Call:" not in final:
                    tool_call_text = self._extract_tool_calls_from_attrs(attrs)
                    if tool_call_text and not final:
                        final = tool_call_text
                    elif tool_call_text:
                        final = f"{final}\n\n{tool_call_text}"
                return final, thinking

        thinking_parts: list[str] = []
        text_parts: list[str] = []
        tool_call_text: str = self._extract_tool_calls_from_attrs(attrs)

        # ── Strategy 2: Use span attributes for structured content ──
        # Attributes like:
        #   llm.output_messages.0.message.contents.0.message_content.text
        #   llm.output_messages.0.message.contents.0.message_content.type
        content_map: dict[int, dict[str, str]] = {}

        for attr_key, attr_val in attrs.items():
            # Parse content parts: llm.output_messages.0.message.contents.N.message_content.{text,type}
            m = re.match(
                r"llm\.output_messages\.\d+\.message\.contents\.(\d+)\.message_content\.(text|type)",
                attr_key,
            )
            if m:
                idx = int(m.group(1))
                field = m.group(2)
                content_map.setdefault(idx, {})[field] = str(attr_val)
                continue

        if content_map:
            # We have structured content parts — separate thinking from text
            # Content parts may include thinking blocks (which are internal
            # reasoning) and text blocks (the actual response).
            # Heuristic: if a text block is very long and contains bullet
            # points / "thinking" markers, treat it as thinking.
            for idx in sorted(content_map.keys()):
                part = content_map[idx]
                part_text = part.get("text", "")
                part_type = part.get("type", "text")

                if not part_text:
                    continue

                # Check if this is a thinking block
                if self._looks_like_thinking(part_text):
                    thinking_parts.append(part_text)
                else:
                    text_parts.append(part_text)

        # If we got useful structured content, return it
        if text_parts:
            final = "\n\n".join(text_parts)
            if tool_call_text:
                final = f"{final}\n\n{tool_call_text}" if final else tool_call_text
            thinking = "\n\n".join(thinking_parts) if thinking_parts else ""
            return final, thinking

        # ── Strategy 3: Fallback to _clean_text ──
        cleaned = self._clean_text(raw_output, is_input=False)
        return cleaned, ""

    def _parse_structured_output(self, raw: str) -> tuple[str, str]:
        """Parse a raw output JSON string and separate thinking from text.

        Handles:
        - Direct candidates[].content.parts[] (Google GenAI format)
        - generations[][].message.kwargs.content (LangChain format)
        - List of {type, text/thinking} dicts
        """
        if not raw:
            return "", ""
        try:
            data = json.loads(raw) if isinstance(raw, str) else raw
        except (json.JSONDecodeError, TypeError):
            return "", ""

        thinking_parts: list[str] = []
        text_parts: list[str] = []

        # Handle list of content parts directly
        if isinstance(data, list):
            for part in data:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "thinking" and part.get("thinking"):
                    thinking_parts.append(part["thinking"])
                elif part.get("type") == "text" and part.get("text"):
                    text_parts.append(part["text"])
            if text_parts or thinking_parts:
                return "\n\n".join(text_parts), "\n\n".join(thinking_parts)
            return "", ""

        if not isinstance(data, dict):
            return str(data), ""

        # Google GenAI format: candidates[0].content.parts[]
        candidates = data.get("candidates", [])
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            for part in parts:
                if not isinstance(part, dict):
                    continue
                if part.get("thought") is True and part.get("text"):
                    thinking_parts.append(part["text"])
                elif part.get("text") and "function_call" not in part:
                    text_parts.append(part["text"])
                elif "function_call" in part:
                    fc = part["function_call"]
                    text_parts.append(f"[Tool Call: {fc.get('name', '')}({json.dumps(fc.get('args', {}))})]")
            if text_parts or thinking_parts:
                return "\n\n".join(text_parts), "\n\n".join(thinking_parts)

        # LangChain format: generations[0][0].message.kwargs.content
        generations = data.get("generations", [])
        if generations and len(generations) > 0:
            group = generations[0]
            if isinstance(group, list) and len(group) > 0:
                gen = group[0]
            elif isinstance(group, dict):
                gen = group
            else:
                gen = None
            if gen:
                # Check message.kwargs.content first (list format)
                msg = gen.get("message", {})
                if isinstance(msg, dict):
                    content = msg.get("kwargs", {}).get("content") or msg.get("content")
                    if isinstance(content, list):
                        for part in content:
                            if not isinstance(part, dict):
                                continue
                            if part.get("type") == "thinking" and part.get("thinking"):
                                thinking_parts.append(part["thinking"])
                            elif part.get("type") == "text" and part.get("text"):
                                text_parts.append(part["text"])
                        # Also extract tool calls
                        tool_calls = msg.get("kwargs", {}).get("tool_calls", [])
                        for tc in tool_calls:
                            if isinstance(tc, dict):
                                text_parts.append(
                                    f"[Tool Call: {tc.get('name', '')}({json.dumps(tc.get('args', {}))})]"
                                )
                        if text_parts or thinking_parts:
                            return "\n\n".join(text_parts), "\n\n".join(thinking_parts)
                    else:
                        if content:
                            text_parts.append(str(content))
                        
                        # Extract tool calls which might be in kwargs directly or inside additional_kwargs
                        kwargs_dict = msg.get("kwargs", {})
                        tool_calls = kwargs_dict.get("tool_calls", [])
                        if not tool_calls and "additional_kwargs" in kwargs_dict:
                            tool_calls = kwargs_dict["additional_kwargs"].get("tool_calls", [])
                        
                        for tc in tool_calls:
                            if isinstance(tc, dict):
                                tc_name = tc.get("name", "")
                                tc_args = tc.get("args", {})
                                if not tc_name and "function" in tc:
                                    tc_name = tc["function"].get("name", "")
                                    tc_args = tc["function"].get("arguments", "{}")
                                    if isinstance(tc_args, str):
                                        try:
                                            tc_args = json.loads(tc_args)
                                        except json.JSONDecodeError:
                                            pass
                                text_parts.append(
                                    f"[Tool Call: {tc_name}({json.dumps(tc_args)})]"
                                )
                        
                        if text_parts or thinking_parts:
                            return "\n\n".join(text_parts), "\n\n".join(thinking_parts)

                # Simple text field
                text = gen.get("text", "")
                if text:
                    return text, ""

        # Try standard dict keys
        for k in ("content", "text", "answer", "summary"):
            if k in data and data[k]:
                return str(data[k]), ""

        return "", ""

    @staticmethod
    def _looks_like_thinking(text: str) -> bool:
        """Heuristic to detect if a text block is thinking/reasoning.

        Thinking blocks typically:
        - Start with bullet points / asterisks
        - Contain phrases like "Self-Correction", "Let me", "I need to"
        - Have reasoning patterns like "Option A:", "Step 1:"
        - Are internal monologue style
        """
        if not text or len(text) < 50:
            return False

        text_lower = text.strip().lower()

        # Strong indicators of thinking
        thinking_markers = [
            "self-correction",
            "self-correction/refinement",
            "let me ",
            "i need to ",
            "i will ",
            "i should ",
            "wait,",
            "actually,",
            "let's try",
            "*   *",  # nested bullet points typical of thinking
            "option a:",
            "option b:",
            "option c:",
            "hypothesis:",
            "execution:",
            "step 1:",
            "query 1:",
            "knowledge retrieval:",
            "constraint check:",
            "final plan:",
            "final polish:",
            "drafting the content",
            "summary structure:",
        ]

        marker_count = sum(1 for m in thinking_markers if m in text_lower)

        # If 2+ thinking markers found, it's likely thinking
        if marker_count >= 2:
            return True

        # Starts with bullet points and contains reasoning language
        if text.strip().startswith("*") and marker_count >= 1:
            return True

        return False

    # -----------------------------------------------------------------
    # Tool Input/Output Cleaning 
    # -----------------------------------------------------------------

    @staticmethod
    def _clean_tool_input(raw: str) -> str:
        """Normalize tool input to just the meaningful query/arguments."""
        if not raw:
            return ""
        raw_str = str(raw).strip()

        # Handle dict-style input like "{'query': 'some query'}"
        try:
            data = json.loads(raw_str.replace("'", '"'))
            if isinstance(data, dict):
                # For single-argument tools, extract just the value
                if len(data) == 1:
                    return str(list(data.values())[0])
                return json.dumps(data)
            return str(data)
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

        # Try Python literal eval for dict-like strings
        if raw_str.startswith("{") and raw_str.endswith("}"):
            try:
                import ast
                data = ast.literal_eval(raw_str)
                if isinstance(data, dict):
                    if len(data) == 1:
                        return str(list(data.values())[0])
                    return json.dumps(data)
            except (ValueError, SyntaxError):
                pass

        return raw_str

    @staticmethod
    def _clean_tool_output(raw: str) -> str:
        """Clean tool output, extracting content from wrapper structures."""
        if not raw:
            return ""
        raw_str = str(raw).strip()

        try:
            data = json.loads(raw_str) if isinstance(raw_str, str) else raw_str
            if isinstance(data, dict):
                # Handle {type: "tool", data: {content: "..."}} wrapper
                if data.get("type") == "tool" and "data" in data:
                    content = data["data"].get("content", "")
                    if content:
                        return str(content)
                # Try standard content keys
                for k in ("content", "output", "result", "text", "answer"):
                    if k in data and data[k]:
                        return str(data[k])
                return json.dumps(data)
            return str(data)
        except (json.JSONDecodeError, TypeError):
            pass

        return raw_str

    # -----------------------------------------------------------------
    # Utilities
    # -----------------------------------------------------------------

    def _resolve_name_via_registry(self, parent_span_id: str, span_index: dict[str, dict], registry_names: set[str]) -> str:
        visited: set[str] = set()
        current = parent_span_id
        while current and current not in visited:
            visited.add(current)
            span = span_index.get(current)
            if span is None: break
            name = span.get("name", "")
            if name in registry_names: return name
            current = span.get("parent_span_id") or ""
        return ""

    def _should_include_length(self, text: str, min_len: int) -> bool:
        if not text: return False
        text_strip = str(text).strip()
        return len(text_strip) > min_len or text_strip.lower() in self.always_include_short

    def _is_excluded_source(self, source: str) -> bool:
        if not source: return True
        for excl in self.exclude_sources:
            if excl in source: return True
        if source.endswith("_query"): return True
        return False

    @staticmethod
    def _is_routing_output(text: str) -> bool:
        """Check if the output text is internal routing/graph machinery."""
        if not text:
            return False
        for pattern in _ROUTING_PATTERNS:
            if pattern in text:
                return True
        # Exact matches for LangGraph routing strings
        if text.strip().lower() in {"db_saver", "writer", "research", "end", "critique"}:
            return True
        return False

    @staticmethod
    def _find_final_output(entries: list[ArtifactInteraction]) -> Optional[str]:
        """Find the best final output from the interaction list.

        Walk backwards to find the last meaningful agent response.
        """
        for e in reversed(entries):
            if e.interaction_type == "agent_response" and e.output_text:
                text = e.output_text.strip()
                # Skip tool call placeholders
                if text.startswith("[Tool Call:"):
                    continue
                if len(text) > 20:
                    return text
        return None

    def _clean_text(self, raw: str, is_input: bool = False) -> str:
        if not raw: return ""
        try:
            data = json.loads(raw) if isinstance(raw, str) else raw
            if isinstance(data, list):
                text_parts = []
                for part in data:
                    if not isinstance(part, dict): continue
                    if part.get("type") == "text" and part.get("text"): text_parts.append(part.get("text", ""))
                    elif part.get("type") == "thinking" and part.get("thinking"): text_parts.append(f"[Thinking] {part.get('thinking')}")
                if text_parts: return "\n\n".join(text_parts)
                return json.dumps(data)
            if isinstance(data, dict):
                for k in ("content", "text", "answer", "summary", "query", "input", "question"):
                    if k in data and data[k]: return str(data[k])
                if data.get("generations") and len(data["generations"]) > 0:
                    group = data["generations"][0]
                    if group and len(group) > 0:
                        gen = group[0]
                        text = gen.get("text", "")
                        if not text and "message" in gen and isinstance(gen["message"], dict):
                            msg_kwargs = gen["message"].get("kwargs", {})
                            content = msg_kwargs.get("content") or gen["message"].get("content")
                            if isinstance(content, list):
                                parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
                                if parts: text = "\n\n".join(parts)
                            elif content: text = str(content)
                        if text: return text
                if "candidates" in data and len(data["candidates"]) > 0:
                    cand = data["candidates"][0]
                    parts = cand.get("content", {}).get("parts", [])
                    text_parts = [p.get("text") for p in parts if p.get("text")]
                    if text_parts: return "\n\n".join(text_parts)
                return json.dumps(data)
            return str(data)
        except (json.JSONDecodeError, TypeError): pass
        return str(raw)

    def _clean_llm_input(self, raw: str) -> tuple[str, list[dict]]:
        if not raw: return "", []
        try:
            data = json.loads(raw) if isinstance(raw, str) else raw
            all_msgs: list[str] = []
            raw_msgs: list[dict] = []
            if isinstance(data, dict) and "messages" in data:
                for msg_group in data["messages"]:
                    group = msg_group if isinstance(msg_group, list) else [msg_group]
                    for msg in group:
                        if not isinstance(msg, dict): continue
                        role = "unknown"
                        if msg.get("id") and "messages" in msg.get("id", []):
                            role = str(msg["id"][-1]).lower().replace("message", "")
                            content = msg.get("kwargs", {}).get("content", "")
                        else:
                            role = str(msg.get("role", "unknown")).lower()
                            content = msg.get("content", "") or msg.get("kwargs", {}).get("content", "")
                        if isinstance(content, list):
                            content = "\n".join([p.get("text", "") if isinstance(p, dict) else str(p) for p in content])
                        label = "[System]" if "system" in role else "[User]" if "human" in role or "user" in role else "[Agent]" if "ai" in role or "assistant" in role or "model" in role else "[Tool]" if "tool" in role else f"[{role.capitalize()}]"
                        all_msgs.append(f"{label} {content}")
                        raw_msgs.append({"role": role, "content": content})
            elif isinstance(data, dict) and "contents" in data:
                for item in data["contents"]:
                    role = item.get("role", "user")
                    content = "\n".join([p.get("text", "") for p in item.get("parts", []) if p.get("text")])
                    all_msgs.append(f"{'[Agent]' if role == 'model' else '[User]'} {content}")
                    raw_msgs.append({"role": role, "content": content})
            if all_msgs: return "\n\n".join(all_msgs), raw_msgs
        except (json.JSONDecodeError, TypeError): pass
        return str(raw), []

    @staticmethod
    def _infer_span_kind(span: dict, explicit_chain_names: set[str] | None = None) -> str:
        """Infer the logical kind of a span from its attributes or name."""
        attrs = span.get("attributes", {})
        span_kind = attrs.get("openinference.span.kind", "")
        if span_kind:
            return span_kind

        span_name = span.get("name", "")
        if span_name.startswith("tool:") or "tool:" in span_name:
            return "TOOL"
        if span_name in ("llm_invoke", "GenerateContent") or any(
            kw in span_name for kw in ("OpenAI", "Google", "Gemini", "ChatGoogleGenerativeAI")
        ):
            return "LLM"
        if explicit_chain_names and span_name in explicit_chain_names:
            return "CHAIN"
        return "CHAIN"

    @staticmethod
    def _dedup_entries(entries: list[ArtifactInteraction]) -> list[ArtifactInteraction]:
        unique: list[ArtifactInteraction] = []
        new_step = 1
        
        for e in entries:
            out_norm = e.output_text.strip().lower()
            inp_norm = e.input_text.strip()
            
            # Check against the last added entry for adjacency deduplication
            if unique:
                last_e = unique[-1]
                last_out_norm = last_e.output_text.strip().lower()
                
                if e.interaction_type == last_e.interaction_type and out_norm == last_out_norm:
                    # They are adjacent and have identical outputs. This is highly likely a parallel instrumentation duplicate.
                    # Merge them: keep the one with the more detailed input text.
                    if len(inp_norm) > len(last_e.input_text.strip()):
                        last_e.input_text = e.input_text
                        last_e.raw_messages = e.raw_messages
                    # Prefer the source name that is NOT a generic model name if possible
                    if "ChatGoogleGenerativeAI" in last_e.source or "GenerateContent" in last_e.source:
                        if "ChatGoogleGenerativeAI" not in e.source and "GenerateContent" not in e.source:
                            last_e.source = e.source
                    # Merge context tools
                    for ct in e.context_tools:
                        if ct not in last_e.context_tools:
                            last_e.context_tools.append(ct)
                    continue # Skip adding as a new entry

            e.step = new_step
            unique.append(e)
            new_step += 1
            
        return unique

    @staticmethod
    def _detect_format(data: dict[str, Any]) -> str:
        if "sessions" in data: return "otel"
        if "spans" in data and data["spans"] and "span_kind" in data["spans"][0]: return "mas"
        return "otel"

    @staticmethod
    def _find_root_span(spans: list[dict]) -> Optional[dict]:
        for span in spans:
            if span.get("parent_span_id") is None: return span
        return None
