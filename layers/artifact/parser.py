"""
Artifact Layer Parser (Layer 4 — Artifact View)

Reads the raw trace JSON and extracts agent/tool I/O interactions
for downstream fact extraction and hallucination analysis.

  1. Detects trace format (OpenTelemetry or custom MAS)
  2. Per-session: extracts ordered tool calls and agent responses
  3. Cleans and deduplicates interactions
  4. Returns a structured ArtifactLayerResult

Only extracts interaction I/O data relevant to fact analysis.
Does NOT extract coordination, handoff, or token-level details.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Optional

from layers.artifact.models import (
    ArtifactInteraction,
    SessionArtifactView,
    ArtifactLayerResult,
)


class ArtifactLayerParser:
    """Parses a MASEF trace JSON and returns an ArtifactLayerResult."""

    def __init__(
        self,
        exclude_sources: Optional[list[str]] = None,
        min_tool_output_len: int = 5,
        min_agent_output_len: int = 10,
        capture_all: bool = False,
    ):
        if exclude_sources is None:
            self.exclude_sources = {
                "fan_out_to_researchers", "orchestrator", "LangGraph",
                "__start__", "__end__", "StateGraph",
            }
        else:
            self.exclude_sources = set(exclude_sources)

        self.min_tool_output_len = min_tool_output_len
        self.min_agent_output_len = min_agent_output_len
        self.always_include_short = {"true", "false", "ok", "error", "success", "failed"}
        self.capture_all = capture_all  # If True, skip length filtering for traces output

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def parse_file(self, path: str | Path) -> ArtifactLayerResult:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        return self.parse(raw)

    def parse(self, raw: dict[str, Any]) -> ArtifactLayerResult:
        trace_format = self._detect_format(raw)

        result = ArtifactLayerResult(
            framework_name=raw.get("agents_registry", {}).get("framework_name", ""),
            export_time=raw.get("export_time", ""),
            trace_format=trace_format,
        )

        if trace_format == "otel":
            self._parse_otel(raw, result)
        else:
            self._parse_mas(raw, result)

        # Aggregate totals across sessions
        result.total_sessions = len(result.sessions)
        result.total_interactions = sum(s.total_interactions for s in result.sessions)
        result.total_tool_interactions = sum(s.tool_interactions for s in result.sessions)
        result.total_agent_interactions = sum(s.agent_interactions for s in result.sessions)

        return result

    # -----------------------------------------------------------------
    # OpenTelemetry / OpenInference format
    # -----------------------------------------------------------------

    def _parse_otel(self, raw: dict, result: ArtifactLayerResult) -> None:
        for raw_session in raw.get("sessions", []):
            session = self._parse_otel_session(raw_session)
            result.sessions.append(session)

    def _parse_otel_session(self, raw_session: dict) -> SessionArtifactView:
        spans = raw_session.get("spans", [])

        # Find root span for input/output
        root = self._find_root_span(spans)
        root_oi = root.get("openinference", {}) if root else {}

        session_id = raw_session.get("session_id", "")
        trace_id = raw_session.get("trace_id", "")

        session = SessionArtifactView(
            session_id=session_id,
            trace_id=trace_id,
            input_query=root_oi.get("input_value"),
            final_output=root_oi.get("output_value"),
        )

        entries: list[ArtifactInteraction] = []
        step = 0

        for span in spans:
            openinf = span.get("openinference", {})
            attrs = span.get("attributes", {})
            span_kind = attrs.get("openinference.span.kind", "")
            span_id = span.get("span_id", "")
            parent_span_id = span.get("parent_span_id", "")

            # Fallback: detect kind from span name if openinference.span.kind missing
            if not span_kind:
                span_name = span.get("name", "")
                if span_name.startswith("tool:"):
                    span_kind = "TOOL"
                elif "tool:" in span_name:
                    span_kind = "TOOL"
                else:
                    span_kind = "CHAIN"

            if span_kind == "TOOL":
                interaction = self._parse_tool_span_otel(span, openinf, attrs, span_id, parent_span_id, session_id, trace_id)
                if interaction is not None:
                    step += 1
                    interaction.step = step
                    entries.append(interaction)

            elif span_kind == "LLM":
                interaction = self._parse_llm_span_otel(span, openinf, attrs, span_id, parent_span_id, session_id, trace_id)
                if interaction is not None:
                    step += 1
                    interaction.step = step
                    entries.append(interaction)

            elif span_kind == "CHAIN":
                interaction = self._parse_chain_span_otel(span, openinf, attrs, span_id, parent_span_id, session_id, trace_id)
                if interaction is not None:
                    step += 1
                    interaction.step = step
                    entries.append(interaction)

        # Deduplicate within session
        entries = self._dedup_entries(entries)

        session.interactions = entries
        session.total_interactions = len(entries)
        session.tool_interactions = sum(1 for e in entries if e.interaction_type == "tool_call")
        session.agent_interactions = sum(1 for e in entries if e.interaction_type == "agent_response")

        return session

    def _parse_tool_span_otel(
        self, span: dict, openinf: dict, attrs: dict,
        span_id: str, parent_span_id: str, session_id: str, trace_id: str
    ) -> Optional[ArtifactInteraction]:
        tool_name = (
            openinf.get("tool_name")
            or attrs.get("tool.name")
            or span.get("name", "unknown_tool")
        )
        if self._is_excluded_source(tool_name):
            return None

        raw_input = openinf.get("input_value", "")
        raw_output = openinf.get("output_value", "")

        if raw_output and raw_output.endswith("..."):
            raw_output = attrs.get("tool.output", raw_output)

        # Store raw I/O for traces, cleaned for standard output
        raw_inp_str = raw_input if isinstance(raw_input, str) else json.dumps(raw_input)
        raw_out_str = raw_output if isinstance(raw_output, str) else json.dumps(raw_output)

        inp = self._clean_text(raw_inp_str, is_input=True)
        out = self._clean_text(raw_out_str, is_input=False)

        # If capture_all mode, skip length filtering
        if not self.capture_all and (not out or not self._should_include_length(out, self.min_tool_output_len)):
            return None
        # In capture_all mode, include even if empty
        if self.capture_all and not out:
            out = raw_out_str

        # Use "tool:" prefix for source
        source = f"tool:{tool_name}"

        return ArtifactInteraction(
            step=0, interaction_type="tool_call", source=source,
            input_text=inp, output_text=out,
            span_id=span_id or None, parent_span_id=parent_span_id or None,
            session_id=session_id, trace_id=trace_id,
        )

    def _parse_llm_span_otel(
        self, span: dict, openinf: dict, attrs: dict,
        span_id: str, parent_span_id: str, session_id: str, trace_id: str
    ) -> Optional[ArtifactInteraction]:
        model_name = openinf.get("llm_model_name", "unknown_model")
        if self._is_excluded_source(model_name):
            return None

        raw_input = openinf.get("input_value", "")
        raw_output = openinf.get("output_value", "")

        raw_inp_str = raw_input if isinstance(raw_input, str) else json.dumps(raw_input)
        raw_out_str = raw_output if isinstance(raw_output, str) else json.dumps(raw_output)

        inp = self._clean_llm_input(raw_inp_str)
        out = self._clean_text(raw_out_str, is_input=False)

        if not self.capture_all and (not out or not self._should_include_length(out, self.min_agent_output_len)):
            return None
        if self.capture_all and not out:
            out = raw_out_str

        # Use "agent:" prefix for source
        source = f"agent:{model_name}"

        return ArtifactInteraction(
            step=0, interaction_type="agent_response", source=source,
            input_text=inp, output_text=out,
            span_id=span_id or None, parent_span_id=parent_span_id or None,
            session_id=session_id, trace_id=trace_id,
        )

    def _parse_chain_span_otel(
        self, span: dict, openinf: dict, attrs: dict,
        span_id: str, parent_span_id: str, session_id: str, trace_id: str
    ) -> Optional[ArtifactInteraction]:
        agent_name = openinf.get("agent_name") or span.get("name", "chain")
        if self._is_excluded_source(agent_name):
            return None

        raw_input = openinf.get("input_value", "")
        raw_output = openinf.get("output_value", "")

        raw_inp_str = raw_input if isinstance(raw_input, str) else json.dumps(raw_input)
        raw_out_str = raw_output if isinstance(raw_output, str) else json.dumps(raw_output)

        inp = self._clean_text(raw_inp_str, is_input=True)
        out = self._clean_text(raw_out_str, is_input=False)

        if not self.capture_all and (not out or not self._should_include_length(out, self.min_agent_output_len)):
            return None
        if self.capture_all and not out:
            out = raw_out_str

        # Use "agent:" prefix for source
        source = f"agent:{agent_name}"

        return ArtifactInteraction(
            step=0, interaction_type="agent_response", source=source,
            input_text=inp, output_text=out,
            span_id=span_id or None, parent_span_id=parent_span_id or None,
            session_id=session_id, trace_id=trace_id,
        )

    # -----------------------------------------------------------------
    # Custom MAS format
    # -----------------------------------------------------------------

    def _parse_mas(self, raw: dict, result: ArtifactLayerResult) -> None:
        """MAS format has a flat spans list — treated as a single session."""
        session_id = "mas-session-0"
        trace_id = raw.get("run_id", "")

        session = SessionArtifactView(
            session_id=session_id,
            trace_id=trace_id,
            input_query=raw.get("task", {}).get("description", ""),
        )

        entries: list[ArtifactInteraction] = []
        step = 0

        for span in raw.get("spans", []):
            attrs = span.get("attributes", {})
            span_id = span.get("span_id", "")
            parent_span_id = span.get("parent_span_id", "")

            if span.get("span_kind") == "TOOL":
                tool_name = attrs.get("tool.name", "unknown_tool")
                if self._is_excluded_source(tool_name):
                    continue

                raw_input = attrs.get("tool.input", "")
                raw_output = attrs.get("tool.output", "")

                raw_inp_str = raw_input if isinstance(raw_input, str) else json.dumps(raw_input)
                raw_out_str = raw_output if isinstance(raw_output, str) else json.dumps(raw_output)

                inp = self._clean_text(raw_inp_str, is_input=True)
                out = self._clean_text(raw_out_str, is_input=False)

                if not self.capture_all and (not out or not self._should_include_length(out, self.min_tool_output_len)):
                    continue
                if self.capture_all and not out:
                    out = raw_out_str

                step += 1
                source = f"tool:{tool_name}"
                entries.append(ArtifactInteraction(
                    step=step, interaction_type="tool_call", source=source,
                    input_text=inp, output_text=out,
                    span_id=span_id or None, parent_span_id=parent_span_id or None,
                    session_id=session_id, trace_id=trace_id,
                ))

            elif span.get("span_kind") == "message":
                sender = attrs.get("mas.message.sender", "unknown_agent")
                if self._is_excluded_source(sender):
                    continue

                raw_content = attrs.get("mas.message.content", "")
                raw_str = raw_content if isinstance(raw_content, str) else json.dumps(raw_content)
                content = self._clean_text(raw_str, is_input=False)

                if not self.capture_all and (not content or not self._should_include_length(content, self.min_agent_output_len)):
                    continue
                if self.capture_all and not content:
                    content = raw_str

                step += 1
                source = f"agent:{sender}"
                entries.append(ArtifactInteraction(
                    step=step, interaction_type="agent_response", source=source,
                    input_text="", output_text=content,
                    span_id=span_id or None, parent_span_id=parent_span_id or None,
                    session_id=session_id, trace_id=trace_id,
                ))

        entries = self._dedup_entries(entries)

        session.interactions = entries
        session.total_interactions = len(entries)
        session.tool_interactions = sum(1 for e in entries if e.interaction_type == "tool_call")
        session.agent_interactions = sum(1 for e in entries if e.interaction_type == "agent_response")

        result.sessions.append(session)

    # -----------------------------------------------------------------
    # Text Cleaning Helpers
    # -----------------------------------------------------------------

    def _should_include_length(self, text: str, min_len: int) -> bool:
        if not text:
            return False
        text_strip = text.strip()
        return len(text_strip) > min_len or text_strip.lower() in self.always_include_short

    def _is_excluded_source(self, source: str) -> bool:
        if not source:
            return True
        for excl in self.exclude_sources:
            if excl in source:
                return True
        return False

    def _clean_text(self, raw: str, is_input: bool = False) -> str:
        """Extract just the meaningful text, avoiding huge JSON dumps if possible."""
        if not raw:
            return ""
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                for k in ("content", "text", "answer", "summary", "query", "input", "question"):
                    if k in data and data[k]:
                        return str(data[k])

                if "generations" in data and data["generations"]:
                    gen = data["generations"][0][0]
                    if "text" in gen:
                        return gen["text"]
                    if "message" in gen and isinstance(gen["message"], dict):
                        return gen["message"].get("kwargs", {}).get("content", "")

                return json.dumps(data)

            if isinstance(data, str):
                return data

            return json.dumps(data)
        except (json.JSONDecodeError, TypeError):
            pass

        if is_input and len(raw) > 500:
            return f"[Shortened Input] {raw[:200]} ... {raw[-200:]}"

        return raw

    def _clean_llm_input(self, raw: str) -> str:
        """Extract user instructions from the LLM prompt, ignoring system prompt."""
        if not raw:
            return ""
        try:
            data = json.loads(raw)
            if isinstance(data, dict) and "messages" in data:
                user_msgs: list[str] = []
                for msg_group in data["messages"]:
                    if isinstance(msg_group, list):
                        for msg in msg_group:
                            if isinstance(msg, dict):
                                role_id = msg.get("id", [""])
                                role_str = str(
                                    role_id[0] if isinstance(role_id, list) else role_id
                                ).lower()
                                content = msg.get("kwargs", {}).get("content", "")
                                if "user" in role_str or "human" in role_str:
                                    user_msgs.append(content)
                    elif isinstance(msg_group, dict):
                        role = str(msg_group.get("role", "")).lower()
                        content = (
                            msg_group.get("content", "")
                            or msg_group.get("kwargs", {}).get("content", "")
                        )
                        if "user" in role or "human" in role:
                            user_msgs.append(content)

                if user_msgs:
                    last_msg = user_msgs[-1]
                    if len(last_msg) > 1000:
                        return f"[Shortened User Message] {last_msg[:500]} ... {last_msg[-500:]}"
                    return f"[User Message] {last_msg}"
                return "[System Prompt Hidden]"
        except (json.JSONDecodeError, TypeError):
            pass

        if len(raw) > 500:
            return f"[Shortened Input] {raw[-500:]}"
        return raw

    # -----------------------------------------------------------------
    # Deduplication
    # -----------------------------------------------------------------

    @staticmethod
    def _dedup_entries(entries: list[ArtifactInteraction]) -> list[ArtifactInteraction]:
        """Remove exact duplicate interactions within a session.
        Preserves span_id and parent_span_id from first occurrence."""
        seen: set[tuple[str, str, str]] = set()
        unique: list[ArtifactInteraction] = []
        new_step = 1
        for e in entries:
            key = (e.source, e.input_text.strip().lower(), e.output_text.strip().lower())
            if key not in seen:
                seen.add(key)
                e.step = new_step
                unique.append(e)
                new_step += 1
        return unique

    # -----------------------------------------------------------------
    # Format Detection
    # -----------------------------------------------------------------

    @staticmethod
    def _detect_format(data: dict[str, Any]) -> str:
        if "sessions" in data:
            return "otel"
        if "spans" in data and data["spans"] and "span_kind" in data["spans"][0]:
            return "mas"
        return "otel"

    @staticmethod
    def _find_root_span(spans: list[dict]) -> Optional[dict]:
        for span in spans:
            if span.get("parent_span_id") is None:
                return span
        return None
