"""
Fact Table Generator
====================
Extracts content from MAS trace JSON files and generates a fact table.

Uses OpenIE (Open Information Extraction) via triplet-extract + spaCy to
decompose text into (Subject, Predicate, Object) triples, then converts
each triple into an atomic fact claim.

For structured tool outputs (columnar data), a lightweight parser is used
since OpenIE is designed for natural language, not table data.

Supports both:
- OpenTelemetry/OpenInference traces (from main project)
- Custom MAS trace format (from layers idea demo)
"""

import json
import os
import re
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, asdict
from datetime import datetime

from layers import config


@dataclass
class Fact:
    """Represents a single extracted fact."""
    fact_id: int
    claim: str
    source: str
    source_type: str  # 'tool' or 'agent'
    span_id: str


# ============================================================================
#  OpenIE Fact Extractor
# ============================================================================

class OpenIEFactExtractor:
    """
    Extracts atomic facts from trace data using OpenIE triplet extraction.

    - Tool outputs: parsed with a columnar/structured parser (tables, key-value)
    - Agent outputs: parsed with OpenIE (triplet-extract + spaCy) to extract
      (Subject, Predicate, Object) triples from natural language, then each
      triple is converted to a fact claim: "The {subject} {predicate} {object}."
    """

    def __init__(self):
        # Lazy import to avoid circular dependency — OpenIEExtractor lives in
        # knowledge_graph.py which also imports from layers.config
        self._openie = None

    def _get_openie(self):
        """Lazy-load the OpenIEExtractor from the knowledge_graph module."""
        if self._openie is None:
            from layers.artifact.knowledge_graph import OpenIEExtractor
            self._openie = OpenIEExtractor()
        return self._openie

    # ------------------------------------------------------------------ #
    # Tool output parsing (structured data — no NLP needed)
    # ------------------------------------------------------------------ #

    def extract_facts_from_tool_output(
        self, text: str, tool_name: str, span_id: str
    ) -> List[Fact]:
        """
        Parse structured tool output into atomic facts.

        Handles the common columnar format produced by database tools:
            Columns: id, user_id, amount, status, description, created_at
            --------------------------------------------------
            881 | 1 | 99.99 | FAILED | Monthly subscription renewal | 2026-02-01 10:30:00

        Each column-value pair becomes one fact.
        """
        facts: List[Fact] = []
        lines = [l.strip() for l in text.strip().splitlines() if l.strip()]

        if not lines:
            return facts

        # Attempt to detect the "Columns: ..." header
        columns: Optional[List[str]] = None
        data_lines: List[str] = []

        for line in lines:
            # Skip separator lines
            if set(line) <= {'-', ' '}:
                continue
            if line.lower().startswith('columns:'):
                raw_cols = line.split(':', 1)[1]
                columns = [c.strip() for c in raw_cols.split(',') if c.strip()]
            else:
                data_lines.append(line)

        if columns and data_lines:
            # Parse each data row
            for row_line in data_lines:
                values = [v.strip() for v in row_line.split('|')]
                for col_idx, col_name in enumerate(columns):
                    if col_idx < len(values):
                        value = values[col_idx]
                        if value:  # skip empty values
                            facts.append(Fact(
                                fact_id=0,  # assigned later
                                claim=f"The {col_name} is {value}.",
                                source=f"tool:{tool_name}",
                                source_type='tool',
                                span_id=span_id
                            ))
        else:
            # Fallback: treat each non-empty line as a fact
            for line in data_lines:
                if len(line) > 10:
                    facts.append(Fact(
                        fact_id=0,
                        claim=line,
                        source=f"tool:{tool_name}",
                        source_type='tool',
                        span_id=span_id
                    ))

        return facts

    # ------------------------------------------------------------------ #
    # Agent (LLM) output parsing — OpenIE
    # ------------------------------------------------------------------ #

    def extract_facts_from_agent_output(
        self, text: str, source: str, span_id: str
    ) -> List[Fact]:
        """
        Parse agent-generated natural language into atomic claim facts
        using OpenIE triplet extraction.

        Strategy:
        1. Run OpenIE (triplet-extract + spaCy) to extract
           (Subject, Predicate, Object) triples from the text.
        2. Convert each triple into a claim sentence:
           "The {subject} {predicate} {object}."
        3. Deduplicate and filter trivial claims.
        """
        extractor = self._get_openie()

        # Extract triplets using OpenIE
        triplets = extractor.extract_triplets(
            text=text,
            agent_id=source,
            span_id=span_id,
            source_type='agent',
        )

        # Convert triplets to Fact objects
        facts: List[Fact] = []
        seen_claims: set = set()

        for triplet in triplets:
            # Build a natural-language claim from the triple
            claim = f"{triplet.subject} {triplet.predicate} {triplet.object}"
            claim = claim.strip()

            # Capitalize first letter
            if claim:
                claim = claim[0].upper() + claim[1:]

            # Ensure it ends with a period
            if claim and not claim.endswith('.'):
                claim += '.'

            # Skip trivially short claims
            if len(claim) < 10:
                continue

            # Deduplicate (case-insensitive)
            key = claim.lower()
            if key not in seen_claims:
                seen_claims.add(key)
                facts.append(Fact(
                    fact_id=0,
                    claim=claim,
                    source=source,
                    source_type='agent',
                    span_id=span_id
                ))

        return facts

    # ------------------------------------------------------------------ #
    # Full trace extraction
    # ------------------------------------------------------------------ #

    def extract_all_facts_from_trace(
        self, data: Dict[str, Any]
    ) -> Tuple[List[Fact], List[Fact]]:
        """
        Walk through the trace and extract all facts using OpenIE.

        Returns:
            (tool_facts, agent_facts)
        """
        tool_facts: List[Fact] = []
        agent_facts: List[Fact] = []

        # Handle OpenTelemetry/OpenInference format
        sessions = data.get('sessions', [])
        for session in sessions:
            for span in session.get('spans', []):
                openinf = span.get('openinference', {})
                attrs = span.get('attributes', {})
                span_kind = attrs.get('openinference.span.kind', '')
                span_id = span.get('span_id', '')

                if span_kind == 'TOOL':
                    tool_name = openinf.get(
                        'tool_name', attrs.get('tool.name', 'unknown')
                    )
                    raw_output = openinf.get('output_value', '')
                    text = self._safe_extract_tool_text(raw_output)
                    if text and len(text) > 10:
                        tool_facts.extend(
                            self.extract_facts_from_tool_output(
                                text, tool_name, span_id
                            )
                        )

                elif span_kind == 'LLM':
                    model_name = openinf.get('llm_model_name', 'unknown')
                    raw_output = openinf.get('output_value', '')
                    text = self._safe_extract_llm_text(raw_output)
                    if text and len(text) > 20:
                        agent_facts.extend(
                            self.extract_facts_from_agent_output(
                                text, f"agent:{model_name}", span_id
                            )
                        )

        # Also handle custom MAS format
        for span in data.get('spans', []):
            span_id = span.get('span_id', '')
            if span.get('span_kind') == 'TOOL':
                attrs = span.get('attributes', {})
                tool_name = attrs.get('tool.name', 'unknown')
                raw = attrs.get('tool.output', '')
                text = self._safe_extract_json_content(raw)
                if text and len(text) > 10:
                    tool_facts.extend(
                        self.extract_facts_from_tool_output(
                            text, tool_name, span_id
                        )
                    )
            elif span.get('span_kind') == 'message':
                attrs = span.get('attributes', {})
                sender = attrs.get('mas.message.sender', 'unknown')
                raw = attrs.get('mas.message.content', '')
                text = self._safe_extract_json_content(raw)
                if text and len(text) > 20:
                    agent_facts.extend(
                        self.extract_facts_from_agent_output(
                            text, f"agent:{sender}", span_id
                        )
                    )

        # Deduplicate within each group
        tool_facts = self._dedup_facts(tool_facts)
        agent_facts = self._dedup_facts(agent_facts)

        return tool_facts, agent_facts

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _safe_extract_tool_text(raw: str) -> str:
        """Extract readable text from a tool span's output_value."""
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return data.get('content', '')
        except Exception:
            pass
        if raw and not raw.startswith('{'):
            return raw
        return ''

    @staticmethod
    def _safe_extract_llm_text(raw: str) -> str:
        """Extract readable text from an LLM span's output_value."""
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
                        return msg.get('kwargs', {}).get('content', '')
        except Exception:
            pass
        return ''

    @staticmethod
    def _safe_extract_json_content(raw: str) -> str:
        """Extract content from a JSON string (MAS format)."""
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
                )
        except Exception:
            pass
        return raw if (raw and not raw.startswith('{')) else ''

    @staticmethod
    def _dedup_facts(facts: List[Fact]) -> List[Fact]:
        """Remove duplicate facts by claim text (case-insensitive)."""
        seen: set = set()
        unique: List[Fact] = []
        for f in facts:
            key = f.claim.lower().strip()
            if key not in seen:
                seen.add(key)
                unique.append(f)
        return unique


# ============================================================================
#  Fact Table Generator (main entry point)
# ============================================================================

class FactTableGenerator:
    """
    Extracts facts from MAS trace JSON and creates a fact table.

    Supports both OpenTelemetry/OpenInference format and custom MAS trace format.
    Uses OpenIE (triplet-extract + spaCy) for natural-language fact extraction.
    """

    def __init__(self):
        """Initialize the generator with the OpenIE fact extractor."""
        self._extractor = OpenIEFactExtractor()

    def detect_trace_format(self, data: Dict[str, Any]) -> str:
        """
        Detect the trace format based on JSON structure.

        Returns:
            'otel' for OpenTelemetry format
            'mas' for custom MAS format
        """
        if 'sessions' in data:
            return 'otel'
        if 'spans' in data and len(data['spans']) > 0:
            first_span = data['spans'][0]
            if 'span_kind' in first_span:
                return 'mas'
        return 'otel'

    # ------------------------------------------------------------------ #
    # Main entry point
    # ------------------------------------------------------------------ #

    def generate_fact_table(
        self,
        input_file: str,
        output_file: str = None
    ) -> Dict[str, Any]:
        """
        Generate a fact table from a trace JSON file.

        Uses OpenIE triplet extraction for agent outputs and structured
        parsing for tool outputs.

        Args:
            input_file: Path to trace JSON file
            output_file: Optional output path

        Returns:
            Fact table dictionary with tool_facts and agent_facts
        """
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        trace_format = self.detect_trace_format(data)
        if trace_format == 'mas':
            task = data.get('task', {})
            task_desc = task.get('description', '')
            run_id = data.get('run_id', '')
        else:
            sessions = data.get('sessions', [])
            run_id = sessions[0].get('trace_id', '') if sessions else ''
            task_desc = ''

        print("Using OpenIE fact extraction (triplet-extract + spaCy)")

        tool_facts, agent_facts = self._extractor.extract_all_facts_from_trace(data)
        print(f"Found {len(tool_facts)} tool facts, {len(agent_facts)} agent facts")

        # Assign sequential fact IDs
        fact_id = 1
        for f in tool_facts + agent_facts:
            f.fact_id = fact_id
            fact_id += 1

        fact_table = {
            "run_id": run_id,
            "task": task_desc,
            "generated_at": datetime.now().isoformat(),
            "trace_format": trace_format,
            "extraction_mode": "openie",
            "summary": {
                "total_facts": len(tool_facts) + len(agent_facts),
                "tool_facts_count": len(tool_facts),
                "agent_facts_count": len(agent_facts)
            },
            "tool_facts": [asdict(f) for f in tool_facts],
            "agent_facts": [asdict(f) for f in agent_facts],
            "all_facts": [asdict(f) for f in tool_facts + agent_facts]
        }

        if output_file:
            os.makedirs(os.path.dirname(output_file) or '.', exist_ok=True)
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(fact_table, f, indent=2, ensure_ascii=False)
            print(f"\n[OK] Generated fact table -> {output_file}")

        print(f"  Tool facts (ground truth): {len(tool_facts)}")
        print(f"  Agent facts (to verify):   {len(agent_facts)}")

        return fact_table


# ============================================================================
#  CLI
# ============================================================================

def main():
    """CLI entry point for standalone usage."""
    import argparse

    parser = argparse.ArgumentParser(description='Generate fact table from MAS trace')
    parser.add_argument('input', help='Input trace JSON file')
    parser.add_argument('-o', '--output', help='Output file path')

    args = parser.parse_args()

    generator = FactTableGenerator()
    generator.generate_fact_table(args.input, args.output)


if __name__ == '__main__':
    main()
