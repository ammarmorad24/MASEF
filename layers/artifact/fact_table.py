"""
Fact Table Generator
====================
Extracts content from MAS trace JSON files and generates a fact table.

Supports two extraction modes:
- Algorithmic (default): Parses structured trace data directly using regex
  and string parsing. No API key needed, zero cost, deterministic results.
- LLM-based (opt-in): Uses OpenRouter API for fact extraction (legacy).

Supports both:
- OpenTelemetry/OpenInference traces (from main project)
- Custom MAS trace format (from layers idea demo)
"""

import json
import os
import re
import requests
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
#  Algorithmic Fact Extractor
# ============================================================================

class AlgorithmicFactExtractor:
    """
    Extracts atomic facts from trace data using deterministic algorithms.
    
    No LLM or API key required. Parses structured trace fields directly:
    - Tool outputs: columnar data ("col1 | col2 ..." rows) → key=value facts
    - Agent outputs: sentences & bullet points → claim facts
    """

    # Words that indicate a sentence is filler (not a verifiable claim)
    _FILLER_PATTERNS = [
        r'^i\'?m sorry',
        r'^hello',
        r'^hi[,!\s]',
        r'^thank you',
        r'^thanks',
        r'^please let me know',
        r'^if you (need|have|would)',
        r'^this can happen',
        r'^i recommend',
        r'^is there anything',
        r'^how can i help',
        r'^let me know',
        r'^don\'t hesitate',
        r'^feel free',
        r'^here are the details',
    ]

    # Patterns that indicate a value worth capturing
    _VALUE_PATTERNS = [
        r'\$[\d,.]+',            # Dollar amounts
        r'\b\d{2,}\b',           # Numbers with 2+ digits  
        r'\b[A-Z]{2,}\b',        # Uppercase status words (FAILED, OK, etc.)
        r'[\w.]+@[\w.]+',        # Email addresses
        r'\b\d{4}[\-/]\d{2}[\-/]\d{2}\b',  # Dates YYYY-MM-DD
        r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s*\d{4}\b',  # Dates like "February 1, 2026"
    ]

    # ------------------------------------------------------------------ #
    # Tool output parsing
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
            for row_idx, row_line in enumerate(data_lines):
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
    # Agent (LLM) output parsing
    # ------------------------------------------------------------------ #

    def extract_facts_from_agent_output(
        self, text: str, source: str, span_id: str
    ) -> List[Fact]:
        """
        Parse agent-generated natural language into atomic claim facts.

        Strategy:
        1. Extract bullet-point items ("- **Key:** Value" or "- Key: Value")
           → each becomes "The {key} is {value}."
        2. Split remaining text into sentences
           → keep only sentences that contain concrete values (numbers,
             names, emails, dates, uppercase status words, etc.)
        3. Filter out filler sentences (greetings, suggestions, etc.)
        """
        facts: List[Fact] = []
        seen_claims: set = set()

        def _add(claim: str):
            """Add claim if it's new and non-trivial."""
            claim = claim.strip()
            if not claim or len(claim) < 10:
                return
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

        lines = text.strip().splitlines()
        non_bullet_lines: List[str] = []

        for line in lines:
            stripped = line.strip()

            # Match bullet items:  - **Key:** Value  or  - Key: Value
            bullet_bold = re.match(
                r'^[-•*]\s*\*\*(.+?)\*\*[:\s]+(.+)', stripped
            )
            bullet_plain = re.match(
                r'^[-•*]\s*([A-Za-z][A-Za-z\s]*):\s+(.+)', stripped
            )

            if bullet_bold:
                key, value = bullet_bold.group(1).strip(), bullet_bold.group(2).strip()
                _add(f"The {key.lower()} is {value}")
            elif bullet_plain:
                key, value = bullet_plain.group(1).strip(), bullet_plain.group(2).strip()
                _add(f"The {key.lower()} is {value}")
            else:
                non_bullet_lines.append(stripped)

        # Split remaining text into sentences
        remaining = ' '.join(non_bullet_lines)
        # Split on sentence-ending punctuation
        sentences = re.split(r'(?<=[.!?])\s+', remaining)

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence or len(sentence) < 15:
                continue

            # Skip filler sentences
            if self._is_filler(sentence):
                continue

            # Keep only sentences that contain concrete values
            if self._has_concrete_value(sentence):
                # Clean up trailing/leading punctuation for consistency
                if not sentence.endswith('.'):
                    sentence = sentence.rstrip(',;:') + '.'
                _add(sentence)

        return facts

    def _is_filler(self, sentence: str) -> bool:
        """Check if a sentence is filler / boilerplate."""
        lower = sentence.lower().strip()
        for pat in self._FILLER_PATTERNS:
            if re.match(pat, lower):
                return True
        return False

    def _has_concrete_value(self, sentence: str) -> bool:
        """Check if a sentence contains at least one concrete value."""
        for pat in self._VALUE_PATTERNS:
            if re.search(pat, sentence):
                return True
        # Also accept if it contains a proper-case name (two+ capitalized words)
        if re.search(r'[A-Z][a-z]+\s+[A-Z][a-z]+', sentence):
            return True
        return False

    # ------------------------------------------------------------------ #
    # Full trace extraction (mirrors the old extract_content + LLM flow)
    # ------------------------------------------------------------------ #

    def extract_all_facts_from_trace(
        self, data: Dict[str, Any]
    ) -> Tuple[List[Fact], List[Fact]]:
        """
        Walk through the trace and extract all facts algorithmically.

        Returns:
            (tool_facts, agent_facts)
        """
        tool_facts: List[Fact] = []
        agent_facts: List[Fact] = []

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
    Default mode is **algorithmic** (no API key needed).
    Pass ``use_llm=True`` to use the legacy LLM-based extraction.
    """
    
    def __init__(self, api_key: str = None, model: str = None, use_llm: bool = False):
        """
        Initialize the generator.
        
        Args:
            api_key: OpenRouter API key (only needed for LLM mode)
            model: Model to use via OpenRouter (only needed for LLM mode)
            use_llm: If True, use LLM-based fact extraction (legacy).
                     If False (default), use deterministic algorithmic extraction.
        """
        self.use_llm = use_llm
        self.api_key = api_key or config.OPENROUTER_API_KEY
        self.model = model or config.MODEL_NAME
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"
        self._algorithmic = AlgorithmicFactExtractor()
    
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
    # Legacy content extraction helpers (used by LLM path)
    # ------------------------------------------------------------------ #

    def extract_content_from_trace(self, data: Dict[str, Any]) -> List[Dict]:
        """Extract text content from trace, auto-detecting format."""
        trace_format = self.detect_trace_format(data)
        if trace_format == 'otel':
            return self._extract_from_otel_trace(data)
        else:
            return self._extract_from_mas_trace(data)
    
    def _extract_from_otel_trace(self, data: Dict[str, Any]) -> List[Dict]:
        """Extract content from OpenTelemetry/OpenInference trace format."""
        contents = []
        for session in data.get('sessions', []):
            for span in session.get('spans', []):
                openinf = span.get('openinference', {})
                attrs = span.get('attributes', {})
                span_kind = attrs.get('openinference.span.kind', '')
                span_id = span.get('span_id', '')
                
                if span_kind == 'TOOL':
                    tool_name = openinf.get('tool_name', attrs.get('tool.name', 'unknown'))
                    output = openinf.get('output_value', '')
                    text = AlgorithmicFactExtractor._safe_extract_tool_text(output)
                    if text and len(text) > 20:
                        contents.append({
                            'text': text,
                            'source': f"tool:{tool_name}",
                            'source_type': 'tool',
                            'span_id': span_id
                        })
                elif span_kind == 'LLM':
                    model_name = openinf.get('llm_model_name', 'unknown')
                    output = openinf.get('output_value', '')
                    text = AlgorithmicFactExtractor._safe_extract_llm_text(output)
                    if text and len(text) > 50:
                        contents.append({
                            'text': text,
                            'source': f"agent:{model_name}",
                            'source_type': 'agent',
                            'span_id': span_id
                        })
        return self._deduplicate(contents)
    
    def _extract_from_mas_trace(self, data: Dict[str, Any]) -> List[Dict]:
        """Extract content from custom MAS trace format."""
        contents = []
        for span in data.get('spans', []):
            if span.get('span_kind') == 'TOOL':
                attrs = span.get('attributes', {})
                tool_output = attrs.get('tool.output', '')
                tool_name = attrs.get('tool.name', 'unknown')
                text = AlgorithmicFactExtractor._safe_extract_json_content(tool_output)
                if text and len(text) > 50:
                    contents.append({
                        'text': text,
                        'source': f"tool:{tool_name}",
                        'source_type': 'tool',
                        'span_id': span.get('span_id', '')
                    })
            elif span.get('span_kind') == 'message':
                attrs = span.get('attributes', {})
                message = attrs.get('mas.message.content', '')
                sender = attrs.get('mas.message.sender', 'unknown')
                text = AlgorithmicFactExtractor._safe_extract_json_content(message)
                if text and len(text) > 50:
                    contents.append({
                        'text': text,
                        'source': f"agent:{sender}",
                        'source_type': 'agent',
                        'span_id': span.get('span_id', '')
                    })
        return self._deduplicate(contents)
    
    @staticmethod
    def _deduplicate(contents: List[Dict]) -> List[Dict]:
        """Remove duplicate content, but keep one from each source type."""
        tool_contents = [c for c in contents if c['source_type'] == 'tool']
        agent_contents = [c for c in contents if c['source_type'] == 'agent']
        
        def dedup_group(items):
            seen = set()
            unique = []
            for item in items:
                key = item['text'][:100]
                if key not in seen:
                    seen.add(key)
                    unique.append(item)
            return unique
        
        return dedup_group(tool_contents) + dedup_group(agent_contents)
    
    # ------------------------------------------------------------------ #
    # LLM-based extraction (legacy, opt-in)
    # ------------------------------------------------------------------ #

    def extract_facts_with_llm(self, text: str) -> List[str]:
        """Use OpenRouter LLM to extract atomic facts from text (legacy)."""
        if not self.api_key:
            raise ValueError(
                "OpenRouter API key not set. Set OPENROUTER_API_KEY env var "
                "or pass api_key. Alternatively, use algorithmic mode (default)."
            )
        
        prompt = """Extract all verifiable atomic facts from the following text.
Each fact should be:
- A single, self-contained statement
- Factually verifiable (can be checked against external sources)
- Atomic (cannot be broken down further)

Return ONLY a JSON array of strings, each string being one fact.
Example: ["Fact 1", "Fact 2", "Fact 3"]

Text:
"""
        response = requests.post(
            self.base_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            },
            json={
                "model": self.model,
                "messages": [
                    {"role": "user", "content": prompt + text}
                ],
                "temperature": 0
            }
        )
        
        if response.status_code != 200:
            raise Exception(f"API error: {response.status_code} - {response.text}")
        
        result = response.json()
        content = result['choices'][0]['message']['content']
        
        try:
            if "```" in content:
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
            facts = json.loads(content.strip())
            return facts if isinstance(facts, list) else []
        except Exception:
            return [line.strip().lstrip("- ").lstrip("\u2022") 
                    for line in content.split("\n") 
                    if line.strip() and not line.startswith("[")]
    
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
        
        Uses algorithmic extraction by default. Pass ``use_llm=True`` to
        the constructor to use legacy LLM-based extraction instead.
        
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
        
        extraction_mode = 'llm' if self.use_llm else 'algorithmic'
        print(f"Extraction mode: {extraction_mode}")
        
        if self.use_llm:
            tool_facts, agent_facts = self._generate_with_llm(data)
        else:
            tool_facts, agent_facts = self._generate_algorithmically(data)
        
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
            "extraction_mode": extraction_mode,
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
    
    def _generate_algorithmically(
        self, data: Dict[str, Any]
    ) -> Tuple[List[Fact], List[Fact]]:
        """Extract facts using the deterministic algorithmic extractor."""
        print("Using algorithmic fact extraction (no API key needed)")
        tool_facts, agent_facts = self._algorithmic.extract_all_facts_from_trace(data)
        print(f"Found {len(tool_facts)} tool facts, {len(agent_facts)} agent facts")
        return tool_facts, agent_facts
    
    def _generate_with_llm(
        self, data: Dict[str, Any]
    ) -> Tuple[List[Fact], List[Fact]]:
        """Extract facts using the legacy LLM-based approach."""
        contents = self.extract_content_from_trace(data)
        print(f"Found {len(contents)} content sources")
        
        tool_facts: List[Fact] = []
        agent_facts: List[Fact] = []
        
        for content in contents:
            print(f"  Extracting facts from {content['source']}...")
            try:
                facts = self.extract_facts_with_llm(content['text'])
            except Exception as e:
                print(f"    Warning: Failed to extract facts: {e}")
                continue
            
            for claim in facts:
                fact = Fact(
                    fact_id=0,
                    claim=claim,
                    source=content['source'],
                    source_type=content['source_type'],
                    span_id=content['span_id']
                )
                if content['source_type'] == 'tool':
                    tool_facts.append(fact)
                else:
                    agent_facts.append(fact)
        
        return tool_facts, agent_facts


# ============================================================================
#  CLI
# ============================================================================

def main():
    """CLI entry point for standalone usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate fact table from MAS trace')
    parser.add_argument('input', help='Input trace JSON file')
    parser.add_argument('-o', '--output', help='Output file path')
    parser.add_argument('--use-llm', action='store_true',
                       help='Use LLM-based extraction (requires API key)')
    parser.add_argument('-m', '--model', default=config.MODEL_NAME,
                       help=f'OpenRouter model (default: {config.MODEL_NAME})')
    parser.add_argument('-k', '--api-key', help='OpenRouter API key')
    
    args = parser.parse_args()
    
    generator = FactTableGenerator(
        api_key=args.api_key, model=args.model, use_llm=args.use_llm
    )
    generator.generate_fact_table(args.input, args.output)


if __name__ == '__main__':
    main()
