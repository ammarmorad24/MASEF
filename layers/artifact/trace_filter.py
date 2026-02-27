"""
Trace Filter
=============
Preprocesses raw MAS trace JSON files to extract only the agent and tool
inputs/outputs that are relevant for LLM-based fact extraction.

Strips away telemetry noise (timing, token counts, span hierarchy metadata)
and produces a clean, compact JSON that the fact-extraction LLM can consume.

Supports both:
- OpenTelemetry / OpenInference traces  (sessions → spans)
- Custom MAS trace format               (flat spans list)
"""

import json
import os
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict, field


@dataclass
class InteractionEntry:
    """A single filtered interaction from the trace."""
    step: int
    type: str           # 'tool_call' or 'agent_response'
    source: str         # tool name or model/agent name
    span_id: str
    input: str
    output: str


@dataclass
class FilteredTrace:
    """The complete filtered trace ready for LLM consumption."""
    trace_id: str
    trace_format: str   # 'otel' or 'mas'
    total_interactions: int = 0
    interactions: List[Dict[str, Any]] = field(default_factory=list)


class TraceFilter:
    """
    Filters raw trace JSON to extract only agent/tool I/O.

    Usage:
        tf = TraceFilter()
        filtered = tf.filter_trace("traces/latest_trace.json")
        tf.save_filtered(filtered, "filtered_trace.json")
    """

    def filter_trace(self, input_path: str) -> FilteredTrace:
        """
        Load a trace file and extract all agent/tool interactions.

        Args:
            input_path: Path to the raw trace JSON file.

        Returns:
            FilteredTrace with only the relevant I/O data.
        """
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        trace_format = self._detect_format(data)

        if trace_format == 'otel':
            interactions = self._filter_otel(data)
            sessions = data.get('sessions', [])
            trace_id = sessions[0].get('trace_id', 'unknown') if sessions else 'unknown'
        else:
            interactions = self._filter_mas(data)
            trace_id = data.get('run_id', 'unknown')

        filtered = FilteredTrace(
            trace_id=trace_id,
            trace_format=trace_format,
            total_interactions=len(interactions),
            interactions=[asdict(entry) for entry in interactions],
        )

        return filtered

    def filter_trace_from_dict(self, data: Dict[str, Any]) -> FilteredTrace:
        """
        Filter trace data already loaded as a dict (no file I/O).

        Args:
            data: The raw trace dict.

        Returns:
            FilteredTrace with only the relevant I/O data.
        """
        trace_format = self._detect_format(data)

        if trace_format == 'otel':
            interactions = self._filter_otel(data)
            sessions = data.get('sessions', [])
            trace_id = sessions[0].get('trace_id', 'unknown') if sessions else 'unknown'
        else:
            interactions = self._filter_mas(data)
            trace_id = data.get('run_id', 'unknown')

        return FilteredTrace(
            trace_id=trace_id,
            trace_format=trace_format,
            total_interactions=len(interactions),
            interactions=[asdict(entry) for entry in interactions],
        )

    def save_filtered(self, filtered: FilteredTrace, output_path: str) -> str:
        """Save filtered trace to a JSON file."""
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(asdict(filtered), f, indent=2, ensure_ascii=False)
        return output_path

    # ------------------------------------------------------------------
    #  OpenTelemetry / OpenInference format
    # ------------------------------------------------------------------

    def _filter_otel(self, data: Dict[str, Any]) -> List[InteractionEntry]:
        """Extract interactions from OpenTelemetry/OpenInference traces."""
        entries: List[InteractionEntry] = []
        step = 0

        for session in data.get('sessions', []):
            for span in session.get('spans', []):
                openinf = span.get('openinference', {})
                attrs = span.get('attributes', {})
                span_kind = attrs.get('openinference.span.kind', '')
                span_id = span.get('span_id', '')

                if span_kind == 'TOOL':
                    tool_name = (
                        openinf.get('tool_name')
                        or attrs.get('tool.name')
                        or span.get('name', 'unknown_tool')
                    )
                    raw_input = openinf.get('input_value', '')
                    raw_output = openinf.get('output_value', '')

                    inp = self._extract_text(raw_input)
                    out = self._extract_tool_text(raw_output)

                    if out and len(out.strip()) > 5:
                        step += 1
                        entries.append(InteractionEntry(
                            step=step,
                            type='tool_call',
                            source=tool_name,
                            span_id=span_id,
                            input=inp,
                            output=out,
                        ))

                elif span_kind == 'LLM':
                    model_name = openinf.get('llm_model_name', 'unknown_model')
                    raw_input = openinf.get('input_value', '')
                    raw_output = openinf.get('output_value', '')

                    inp = self._extract_llm_input(raw_input)
                    out = self._extract_llm_output(raw_output)

                    if out and len(out.strip()) > 10:
                        step += 1
                        entries.append(InteractionEntry(
                            step=step,
                            type='agent_response',
                            source=model_name,
                            span_id=span_id,
                            input=inp,
                            output=out,
                        ))

                elif span_kind == 'CHAIN':
                    # Chains sometimes carry the orchestrator-level I/O
                    raw_input = openinf.get('input_value', '')
                    raw_output = openinf.get('output_value', '')
                    agent_name = (
                        openinf.get('agent_name')
                        or span.get('name', 'chain')
                    )

                    inp = self._extract_text(raw_input)
                    out = self._extract_text(raw_output)

                    if out and len(out.strip()) > 10:
                        step += 1
                        entries.append(InteractionEntry(
                            step=step,
                            type='agent_response',
                            source=agent_name,
                            span_id=span_id,
                            input=inp,
                            output=out,
                        ))

        return entries

    # ------------------------------------------------------------------
    #  Custom MAS trace format
    # ------------------------------------------------------------------

    def _filter_mas(self, data: Dict[str, Any]) -> List[InteractionEntry]:
        """Extract interactions from custom MAS trace format."""
        entries: List[InteractionEntry] = []
        step = 0

        for span in data.get('spans', []):
            span_id = span.get('span_id', '')
            attrs = span.get('attributes', {})

            if span.get('span_kind') == 'TOOL':
                tool_name = attrs.get('tool.name', 'unknown_tool')
                raw_input = attrs.get('tool.input', '')
                raw_output = attrs.get('tool.output', '')

                inp = self._extract_json_content(raw_input)
                out = self._extract_json_content(raw_output)

                if out and len(out.strip()) > 5:
                    step += 1
                    entries.append(InteractionEntry(
                        step=step,
                        type='tool_call',
                        source=tool_name,
                        span_id=span_id,
                        input=inp,
                        output=out,
                    ))

            elif span.get('span_kind') == 'message':
                sender = attrs.get('mas.message.sender', 'unknown_agent')
                raw = attrs.get('mas.message.content', '')
                content = self._extract_json_content(raw)

                if content and len(content.strip()) > 10:
                    step += 1
                    entries.append(InteractionEntry(
                        step=step,
                        type='agent_response',
                        source=sender,
                        span_id=span_id,
                        input='',  # MAS format stores content inline
                        output=content,
                    ))

        return entries

    # ------------------------------------------------------------------
    #  Text extraction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_text(raw: str) -> str:
        """Generic text extraction — try JSON first, fall back to raw."""
        if not raw:
            return ''
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                # Common keys for content
                for key in ('content', 'text', 'query', 'input', 'question'):
                    if key in data:
                        return str(data[key])
                return json.dumps(data, ensure_ascii=False)
            if isinstance(data, str):
                return data
            return json.dumps(data, ensure_ascii=False)
        except (json.JSONDecodeError, TypeError):
            return raw

    @staticmethod
    def _extract_tool_text(raw: str) -> str:
        """Extract readable text from a tool span's output_value."""
        if not raw:
            return ''
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return data.get('content', '') or json.dumps(data, ensure_ascii=False)
        except (json.JSONDecodeError, TypeError):
            pass
        return raw

    @staticmethod
    def _extract_llm_input(raw: str) -> str:
        """Extract the user/system messages from an LLM span's input_value."""
        if not raw:
            return ''
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                messages = data.get('messages', [])
                if messages:
                    # Concatenate all message contents
                    parts = []
                    for msg_group in messages:
                        if isinstance(msg_group, list):
                            for msg in msg_group:
                                if isinstance(msg, dict):
                                    content = msg.get('kwargs', {}).get('content', '')
                                    role = msg.get('id', [''])[0] if isinstance(msg.get('id'), list) else ''
                                    if content:
                                        parts.append(f"[{role}] {content}" if role else content)
                        elif isinstance(msg_group, dict):
                            content = msg_group.get('content', '') or msg_group.get('kwargs', {}).get('content', '')
                            if content:
                                parts.append(content)
                    return '\n'.join(parts) if parts else raw
                return raw
        except (json.JSONDecodeError, TypeError):
            pass
        return raw

    @staticmethod
    def _extract_llm_output(raw: str) -> str:
        """Extract readable text from an LLM span's output_value."""
        if not raw:
            return ''
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                gens = data.get('generations', [[]])
                if gens and gens[0]:
                    gen = gens[0][0]
                    text = gen.get('text', '')
                    if text:
                        return text
                    msg = gen.get('message', {})
                    if isinstance(msg, dict):
                        content = msg.get('kwargs', {}).get('content', '')
                        if content:
                            return content
        except (json.JSONDecodeError, TypeError):
            pass
        return raw if raw and not raw.startswith('{') else ''

    @staticmethod
    def _extract_json_content(raw: str) -> str:
        """Extract content from a JSON string (MAS custom format)."""
        if not raw:
            return ''
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                if data.get('error') or data.get('fallback'):
                    return ''
                return (
                    data.get('answer', '')
                    or data.get('content', '')
                    or data.get('summary', '')
                    or data.get('text', '')
                    or json.dumps(data, ensure_ascii=False)
                )
        except (json.JSONDecodeError, TypeError):
            pass
        return raw if (raw and not raw.startswith('{')) else ''

    # ------------------------------------------------------------------
    #  Format detection
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_format(data: Dict[str, Any]) -> str:
        """Detect trace format: 'otel' or 'mas'."""
        if 'sessions' in data:
            return 'otel'
        if 'spans' in data and data['spans']:
            first = data['spans'][0]
            if 'span_kind' in first:
                return 'mas'
        return 'otel'


# ============================================================================
#  CLI
# ============================================================================

def main():
    """CLI entry point: filter a trace file and print or save the result."""
    import argparse

    parser = argparse.ArgumentParser(
        description='Filter MAS trace to extract agent/tool I/O for fact extraction'
    )
    parser.add_argument('input', help='Input trace JSON file')
    parser.add_argument('-o', '--output', help='Output filtered JSON file')
    parser.add_argument('--pretty', action='store_true', default=True,
                        help='Pretty-print JSON output (default: True)')

    args = parser.parse_args()

    tf = TraceFilter()
    filtered = tf.filter_trace(args.input)

    if args.output:
        tf.save_filtered(filtered, args.output)
        print(f"[OK] Filtered trace -> {args.output}")
    else:
        print(json.dumps(asdict(filtered), indent=2, ensure_ascii=False))

    print(f"  Total interactions extracted: {filtered.total_interactions}")


if __name__ == '__main__':
    main()
