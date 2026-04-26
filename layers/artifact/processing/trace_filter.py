"""
Trace Filter
=============
Preprocesses raw MAS trace JSON files to extract only the agent and tool
inputs/outputs that are relevant for LLM-based fact extraction.

Stripped away telemetry noise (timing, token counts, span hierarchy metadata)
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
    input: str
    output: str


@dataclass
class FilteredTrace:
    """The complete filtered trace ready for LLM consumption."""
    total_interactions: int = 0
    interactions: List[Dict[str, Any]] = field(default_factory=list)


class TraceFilter:
    """
    Filters raw trace JSON to extract only agent/tool I/O.
    """

    def __init__(
        self,
        exclude_sources: Optional[List[str]] = None,
        min_tool_output_len: int = 5,
        min_agent_output_len: int = 10,
    ):
        if exclude_sources is None:
            self.exclude_sources = {
                "fan_out_to_researchers", "orchestrator", "LangGraph", 
                "__start__", "__end__", "StateGraph"
            }
        else:
            self.exclude_sources = set(exclude_sources)
            
        self.min_tool_output_len = min_tool_output_len
        self.min_agent_output_len = min_agent_output_len
        self.always_include_short = {"true", "false", "ok", "error", "success", "failed"}

    def filter_trace(self, input_path: str) -> FilteredTrace:
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return self.filter_trace_from_dict(data)

    def filter_trace_from_dict(self, data: Dict[str, Any]) -> FilteredTrace:
        trace_format = self._detect_format(data)

        if trace_format == 'otel':
            interactions = self._filter_otel(data)
        else:
            interactions = self._filter_mas(data)

        return FilteredTrace(
            total_interactions=len(interactions),
            interactions=[asdict(e) for e in interactions],
        )

    def save_filtered(self, filtered: FilteredTrace, output_path: str) -> str:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(asdict(filtered), f, indent=2, ensure_ascii=False)
        return output_path

    # ------------------------------------------------------------------
    #  Extraction Logic
    # ------------------------------------------------------------------

    def _should_include_length(self, text: str, min_len: int) -> bool:
        if not text:
            return False
        text_strip = text.strip()
        if len(text_strip) > min_len or text_strip.lower() in self.always_include_short:
            return True
        return False

    def _is_excluded_source(self, source: str) -> bool:
        if not source:
            return True
        for excl in self.exclude_sources:
            if excl in source:
                return True
        if source.endswith("_query"):
            return True
        return False

    def _filter_otel(self, data: Dict[str, Any]) -> List[InteractionEntry]:
        entries: List[InteractionEntry] = []
        step = 0

        for session in data.get('sessions', []):
            for span in session.get('spans', []):
                openinf = span.get('openinference', {})
                attrs = span.get('attributes', {})
                span_kind = attrs.get('openinference.span.kind', '')

                if span_kind == 'TOOL':
                    tool_name = (
                        openinf.get('tool_name') or 
                        attrs.get('tool.name') or 
                        span.get('name', 'unknown_tool')
                    )
                    if self._is_excluded_source(tool_name):
                        continue

                    raw_input = openinf.get('input_value', '')
                    raw_output = openinf.get('output_value', '')
                    
                    if raw_output and raw_output.endswith('...'):
                        raw_output = attrs.get('tool.output', raw_output)

                    inp = self._clean_text(raw_input, is_input=True)
                    out = self._clean_text(raw_output, is_input=False)

                    if out and self._should_include_length(out, self.min_tool_output_len):
                        step += 1
                        entries.append(InteractionEntry(
                            step=step, type='tool_call', source=tool_name, 
                            input=inp, output=out
                        ))

                elif span_kind == 'LLM':
                    model_name = openinf.get('llm_model_name', 'unknown_model')
                    if self._is_excluded_source(model_name):
                        continue

                    raw_input = openinf.get('input_value', '')
                    raw_output = openinf.get('output_value', '')

                    inp = self._clean_llm_input(raw_input)
                    out = self._clean_text(raw_output, is_input=False)

                    if out and self._should_include_length(out, self.min_agent_output_len):
                        step += 1
                        entries.append(InteractionEntry(
                            step=step, type='agent_response', source=model_name,
                            input=inp, output=out
                        ))

                elif span_kind == 'CHAIN':
                    agent_name = openinf.get('agent_name') or span.get('name', 'chain')
                    if self._is_excluded_source(agent_name):
                        continue

                    raw_input = openinf.get('input_value', '')
                    raw_output = openinf.get('output_value', '')

                    inp = self._clean_text(raw_input, is_input=True)
                    out = self._clean_text(raw_output, is_input=False)

                    if out and self._should_include_length(out, self.min_agent_output_len):
                        step += 1
                        entries.append(InteractionEntry(
                            step=step, type='agent_response', source=agent_name,
                            input=inp, output=out
                        ))

        return self._dedup_entries(entries)

    def _filter_mas(self, data: Dict[str, Any]) -> List[InteractionEntry]:
        entries: List[InteractionEntry] = []
        step = 0

        for span in data.get('spans', []):
            attrs = span.get('attributes', {})

            if span.get('span_kind') == 'TOOL':
                tool_name = attrs.get('tool.name', 'unknown_tool')
                if self._is_excluded_source(tool_name):
                    continue

                raw_input = attrs.get('tool.input', '')
                raw_output = attrs.get('tool.output', '')

                inp = self._clean_text(raw_input, is_input=True)
                out = self._clean_text(raw_output, is_input=False)

                if out and self._should_include_length(out, self.min_tool_output_len):
                    step += 1
                    entries.append(InteractionEntry(
                        step=step, type='tool_call', source=tool_name,
                        input=inp, output=out
                    ))

            elif span.get('span_kind') == 'message':
                sender = attrs.get('mas.message.sender', 'unknown_agent')
                if self._is_excluded_source(sender):
                    continue

                raw = attrs.get('mas.message.content', '')
                content = self._clean_text(raw, is_input=False)

                if content and self._should_include_length(content, self.min_agent_output_len):
                    step += 1
                    entries.append(InteractionEntry(
                        step=step, type='agent_response', source=sender,
                        input='', output=content
                    ))

        return self._dedup_entries(entries)

    # ------------------------------------------------------------------
    #  Clean Text Extractors
    # ------------------------------------------------------------------

    def _clean_text(self, raw: str, is_input: bool = False) -> str:
        """Extracts just the meaningful text, avoiding huge JSON dumps if possible."""
        if not raw:
            return ''
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                # Try to find standard text keys
                for k in ('content', 'text', 'answer', 'summary', 'query', 'input', 'question'):
                    if k in data and data[k]:
                        return str(data[k])
                
                # If there are generations (LLM output format)
                if 'generations' in data and data['generations']:
                    gen = data['generations'][0][0]
                    if 'text' in gen: return gen['text']
                    if 'message' in gen and isinstance(gen['message'], dict):
                        return gen['message'].get('kwargs', {}).get('content', '')
                        
                # Fallback purely to strings without indentation
                return json.dumps(data)
            
            if isinstance(data, str):
                return data
                
            return json.dumps(data)
        except (json.JSONDecodeError, TypeError):
            pass
        
        # Trim very long inputs to avoid context bloat
        if is_input and len(raw) > 500:
            return f"[Shortened Input] {raw[:200]} ... {raw[-200:]}"
            
        return raw

    def _clean_llm_input(self, raw: str) -> str:
        """Extract user instructions from the LLM prompt, ignoring system prompt."""
        if not raw:
            return ''
        try:
            data = json.loads(raw)
            if isinstance(data, dict) and 'messages' in data:
                user_msgs = []
                for msg_group in data['messages']:
                    if isinstance(msg_group, list):
                        for msg in msg_group:
                            if isinstance(msg, dict):
                                role_id = msg.get('id', [''])
                                role_str = str(role_id[0] if isinstance(role_id, list) else role_id).lower()
                                content = msg.get('kwargs', {}).get('content', '')
                                if 'user' in role_str or 'human' in role_str:
                                    user_msgs.append(content)
                    elif isinstance(msg_group, dict):
                        role = str(msg_group.get('role', '')).lower()
                        content = msg_group.get('content', '') or msg_group.get('kwargs', {}).get('content', '')
                        if 'user' in role or 'human' in role:
                            user_msgs.append(content)
                
                if user_msgs:
                    # Only keep the very last user message to avoid context window explosion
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

    def _dedup_entries(self, entries: List[InteractionEntry]) -> List[InteractionEntry]:
        """Remove exact duplicate tool calls and results"""
        seen = set()
        unique = []
        new_step = 1
        for e in entries:
            key = (e.source, e.input.strip().lower(), e.output.strip().lower())
            if key not in seen:
                seen.add(key)
                e.step = new_step
                unique.append(e)
                new_step += 1
        return unique

    @staticmethod
    def _detect_format(data: Dict[str, Any]) -> str:
        if 'sessions' in data: return 'otel'
        if 'spans' in data and data['spans'] and 'span_kind' in data['spans'][0]: return 'mas'
        return 'otel'


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Filter MAS trace to extract agent/tool I/O for fact extraction')
    parser.add_argument('input', help='Input trace JSON file')
    parser.add_argument('-o', '--output', help='Output filtered JSON file')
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
