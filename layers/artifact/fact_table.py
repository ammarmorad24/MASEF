"""
Fact Table Generator
====================
Extracts every possible fact from MAS trace JSON files using an LLM
(gpt-oss-120 via OpenRouter) for deep, context-aware fact extraction.

Pipeline:
  1. TraceFilter  -> strips raw trace to agent/tool I/O only
  2. LLM prompt   -> comprehensive FastFact-style extraction prompt
  3. LLM call     -> gpt-oss-120 processes the filtered trace
  4. Parse        -> LLM JSON response -> Fact objects -> fact table

Handles natural language, coding/math, ambiguous, and implicit facts.
"""

import json
import os
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

from layers import config
from layers.artifact.parser import ArtifactLayerParser
from layers.artifact.models import ArtifactLayerResult


@dataclass
class Fact:
    """Represents a single extracted fact."""
    fact_id: int
    claim: str
    source: str
    source_type: str          # 'tool' or 'agent'
    confidence: str = 'direct'  # 'direct', 'inferred', or 'ambiguous'


# ============================================================================
#  LLM Fact Extractor
# ============================================================================

class LLMFactExtractor:
    """
    Extracts atomic facts from trace data using an LLM.

    Steps:
      1. Filter the trace to extract only agent/tool I/O
      2. Load the fact extraction prompt
      3. Send filtered interactions + prompt to the LLM
      4. Parse the structured JSON response into Fact objects

    For very large traces, interactions are batched to stay within
    context window limits.
    """

    # Maximum interactions per LLM call (to avoid token overflow)
    MAX_INTERACTIONS_PER_BATCH = 3

    def __init__(self, model: str = None):
        """
        Initialize the LLM fact extractor.

        Args:
            model: Override the model name (default from config.FACT_LLM_MODEL)
        """
        self._model = model or config.FACT_LLM_MODEL
        self._parser = ArtifactLayerParser()
        self._prompt_template = self._load_prompt()
        self._llm = None

    def _load_prompt(self) -> str:
        """Load the fact extraction prompt from the txt file."""
        prompt_path = Path(__file__).parent / 'process_facts_prompt.txt'
        if not prompt_path.exists():
            raise FileNotFoundError(
                f"Fact extraction prompt not found at {prompt_path}. "
                f"Please ensure process_facts_prompt.txt exists."
            )
        return prompt_path.read_text(encoding='utf-8')

    def _get_llm(self):
        """Lazy-load the LLM via core/llm.py patterns."""
        if self._llm is None:
            from core.llm import LLMConfig, get_llm

            llm_config = LLMConfig.openrouter(
                model=self._model,
                temperature=0.0,
                max_tokens=16000,
            )
            self._llm = get_llm(llm_config)
        return self._llm

    # ------------------------------------------------------------------ #
    #  Main extraction
    # ------------------------------------------------------------------ #

    def extract_facts_from_trace(
        self, data: Dict[str, Any], output_dir: Optional[str] = None
    ) -> List[Fact]:
        """
        Extract all facts from trace data using the LLM.

        Args:
            data: Raw trace dict (loaded from JSON file)
            output_dir: Optional directory to save the parsed artifact JSON for inspection

        Returns:
            List of Fact objects
        """
        # Step 1: Try to load from artifact_layer_traces.json if available
        artifact_traces = self._load_artifact_layer_traces(output_dir)

        if artifact_traces:
            # Use the pre-parsed artifact_layer_traces.json
            print("  Using artifact_layer_traces.json for fact extraction")
            interactions = self._flatten_artifact_traces(artifact_traces)
        else:
            # Fall back to parsing the raw trace
            artifact_result = self._parser.parse(data)

            if artifact_result.total_interactions == 0:
                print("  [WARN] No interactions found in the trace.")
                return []

            print(f"  Parsed trace: {artifact_result.total_interactions} interactions "
                  f"across {artifact_result.total_sessions} session(s)")

            # Save the parsed result for inspection if requested
            if output_dir:
                parsed_path = os.path.join(output_dir, "parsed_artifact.json")
                os.makedirs(os.path.dirname(parsed_path) or '.', exist_ok=True)
                with open(parsed_path, 'w', encoding='utf-8') as f:
                    json.dump(artifact_result.to_dict(), f, indent=2, ensure_ascii=False)
                print(f"  [INFO] Saved parsed artifact for inspection -> {parsed_path}")

            interactions = artifact_result.all_interactions_flat()

        # Step 2: Batch interactions for LLM prompt and extract facts
        all_facts: List[Fact] = []
        batches = self._create_batches(interactions)

        print(f"  Processing in {len(batches)} batch(es)...")

        for batch_idx, batch in enumerate(batches):
            print(f"  Batch {batch_idx + 1}/{len(batches)}: "
                  f"{len(batch)} interactions")

            batch_facts = self._extract_batch(batch)
            all_facts.extend(batch_facts)

            print(f"    -> Extracted {len(batch_facts)} facts")

        # Renumber facts sequentially
        for i, fact in enumerate(all_facts, start=1):
            fact.fact_id = i

        # Deduplicate
        all_facts = self._dedup_facts(all_facts)

        return all_facts

    @staticmethod
    def _load_artifact_layer_traces(output_dir: Optional[str]) -> Optional[Dict[str, Any]]:
        """Load artifact_layer_traces.json from output directory if it exists."""
        if not output_dir:
            return None

        traces_path = os.path.join(output_dir, "artifact_layer_traces.json")
        if not os.path.exists(traces_path):
            return None

        try:
            with open(traces_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return None

    @staticmethod
    def _flatten_artifact_traces(artifact_traces: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Convert artifact_layer_traces.json to LLM-compatible flat interactions.

        The traces format has:
          - span_id, source (e.g., "tool:query_database" or "agent:gpt-4o")
          - input_text, output_text

        This transforms them into the format expected by the LLM prompt:
          - step, type, source, input, output
        """
        flat = []
        step = 0

        for session in artifact_traces.get("sessions", []):
            for interaction in session.get("interactions", []):
                step += 1
                flat.append({
                    "step": step,
                    "type": interaction.get("interaction_type", ""),
                    "source": interaction.get("source", ""),
                    "input": interaction.get("input_text", ""),
                    "output": interaction.get("output_text", ""),
                    # Include span_id for cross-layer reference
                    "span_id": interaction.get("span_id", ""),
                })

        return flat

    def _create_batches(
        self, interactions: List[Dict[str, Any]]
    ) -> List[List[Dict[str, Any]]]:
        """Split interactions into batches for the LLM."""
        if len(interactions) <= self.MAX_INTERACTIONS_PER_BATCH:
            return [interactions]

        batches = []
        for i in range(0, len(interactions), self.MAX_INTERACTIONS_PER_BATCH):
            batches.append(
                interactions[i:i + self.MAX_INTERACTIONS_PER_BATCH]
            )
        return batches

    def _extract_batch(
        self, interactions: List[Dict[str, Any]]
    ) -> List[Fact]:
        """Send a batch of interactions to the LLM and parse the response."""
        llm = self._get_llm()

        # Build the full prompt
        interactions_json = json.dumps(interactions, indent=2, ensure_ascii=False)
        full_prompt = self._prompt_template + "\n" + interactions_json

        # Call the LLM
        try:
            response = llm.invoke(full_prompt)
            raw_text = response.content if hasattr(response, 'content') else str(response)
        except Exception as e:
            print(f"    [ERROR] LLM call failed: {e}")
            return []

        # Parse the response
        return self._parse_llm_response(raw_text)

    def _parse_llm_response(self, raw_text: str) -> List[Fact]:
        """Parse the LLM's JSON response into Fact objects."""
        # Try to extract JSON from the response
        json_str = self._extract_json_from_response(raw_text)

        if not json_str:
            print("    [WARN] Could not extract JSON from LLM response.")
            print(f"    Response preview: {raw_text[:200]}...")
            return []
            
        try:
            data = self._decode_json_payload(json_str)
            print(f"    [DEBUG] Parsed JSON keys: {list(data.keys())}")
        except json.JSONDecodeError as e:
            print(f"    [WARN] Failed to parse LLM JSON: {e}")
            # Try a ruthless regex extraction to salvage any complete fact objects
            import re
            
            salvaged_facts = []
            # Find anything that looks like a complete fact object: {...}
            # We look for something starting with { and ending with } that has fact_id
            fact_matches = re.finditer(r'\{[^{]*?"fact_id"[^{]*?\}', json_str, re.DOTALL)
            
            for match in fact_matches:
                try:
                    fact_obj = json.loads(match.group(0))
                    salvaged_facts.append(fact_obj)
                except json.JSONDecodeError:
                    pass
                    
            if salvaged_facts:
                print(f"    [INFO] Successfully salvaged {len(salvaged_facts)} facts via regex.")
                data = {"facts": salvaged_facts}
            else:
                print(f"    JSON preview: {json_str[:200]}...")
                with open("failed_json.txt", "w", encoding="utf-8") as dump_f:
                    dump_f.write(json_str)
                print("    [DEBUG] Dumped broken JSON to failed_json.txt")
                return []

        # Extract facts from the parsed response
        raw_facts = data.get('facts', [])
        print(f"    [DEBUG] Found {len(raw_facts)} raw facts in JSON")
        
        facts: List[Fact] = []

        for rf in raw_facts:
            claim = rf.get('claim', '').strip()
            if not claim or len(claim) < 5:
                continue

            # Ensure claim ends with a period
            if not claim.endswith('.'):
                claim += '.'

            facts.append(Fact(
                fact_id=rf.get('fact_id', 0),
                claim=claim,
                source=rf.get('source', 'unknown'),
                source_type=rf.get('source_type', 'agent'),
                confidence=rf.get('confidence', 'direct'),
            ))

        return facts

    @staticmethod
    def _extract_json_from_response(text: str) -> Optional[str]:
        """
        Extract a JSON object from the LLM response text.

        Handles cases where the LLM wraps JSON in markdown code fences
        or adds extra text before/after.
        """
        text = text.strip()

        # Case 1: Clean JSON starting with a JSON container
        if text.startswith('{') or text.startswith('['):
            return text

        # Case 2: Markdown code fence
        if '```json' in text:
            start = text.index('```json') + 7
            end = text.index('```', start)
            return text[start:end].strip()

        if '```' in text:
            start = text.index('```') + 3
            # Skip optional language identifier on same line
            newline = text.index('\n', start)
            start = newline + 1
            end = text.index('```', start)
            return text[start:end].strip()

        # Case 3: Find the first JSON container and return from there.
        first_object = text.find('{')
        first_array = text.find('[')
        candidates = [idx for idx in (first_object, first_array) if idx != -1]
        if candidates:
            return text[min(candidates):]

        return None

    @staticmethod
    def _decode_json_payload(payload: str) -> Dict[str, Any]:
        """Decode the first JSON value and ignore any trailing model chatter."""
        decoder = json.JSONDecoder()
        stripped = payload.lstrip()
        data, end_index = decoder.raw_decode(stripped)

        trailing = stripped[end_index:].strip()
        if trailing:
            print("    [INFO] Ignored trailing non-JSON text from LLM response.")

        if isinstance(data, list):
            return {"facts": data}
        if isinstance(data, dict):
            return data

        raise json.JSONDecodeError("Top-level JSON must be an object or array.", payload, 0)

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
        # Renumber after dedup
        for i, fact in enumerate(unique, start=1):
            fact.fact_id = i
        return unique


# ============================================================================
#  Fact Table Generator (main entry point)
# ============================================================================

class FactTableGenerator:
    """
    Extracts facts from MAS trace JSON and creates a fact table.

    Uses an LLM (gpt-oss-120) for deep, context-aware fact extraction
    that handles natural language, code, math, and ambiguous claims.
    """

    def __init__(self, model: str = None):
        """
        Initialize the generator.

        Args:
            model: Override the LLM model name (default from config)
        """
        self._extractor = LLMFactExtractor(model=model)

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
    #  Main entry point
    # ------------------------------------------------------------------ #

    def generate_fact_table(
        self,
        input_file: str,
        output_file: str = None
    ) -> Dict[str, Any]:
        """
        Generate a fact table from a trace JSON file.

        Uses LLM-based extraction for comprehensive fact coverage.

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

        print(f"Using LLM fact extraction (model: {self._extractor._model})")
        
        output_dir = os.path.dirname(output_file) if output_file else None
        all_facts = self._extractor.extract_facts_from_trace(data, output_dir=output_dir)

        # Split into tool and agent facts
        tool_facts = [f for f in all_facts if f.source_type == 'tool']
        agent_facts = [f for f in all_facts if f.source_type == 'agent']

        print(f"Found {len(tool_facts)} tool facts, {len(agent_facts)} agent facts")

        # Count confidence levels
        ambiguous_count = sum(1 for f in all_facts if f.confidence == 'ambiguous')
        inferred_count = sum(1 for f in all_facts if f.confidence == 'inferred')

        fact_table = {
            "run_id": run_id,
            "task": task_desc,
            "generated_at": datetime.now().isoformat(),
            "trace_format": trace_format,
            "extraction_mode": "llm",
            "extraction_model": self._extractor._model,
            "summary": {
                "total_facts": len(all_facts),
                "tool_facts_count": len(tool_facts),
                "agent_facts_count": len(agent_facts),
                "ambiguous_count": ambiguous_count,
                "inferred_count": inferred_count,
            },
            "tool_facts": [asdict(f) for f in tool_facts],
            "agent_facts": [asdict(f) for f in agent_facts],
            "all_facts": [asdict(f) for f in all_facts],
        }

        if output_file:
            os.makedirs(os.path.dirname(output_file) or '.', exist_ok=True)
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(fact_table, f, indent=2, ensure_ascii=False)
            print(f"\n[OK] Generated fact table -> {output_file}")

        print(f"  Tool facts (ground truth): {len(tool_facts)}")
        print(f"  Agent facts (to verify):   {len(agent_facts)}")
        if ambiguous_count:
            print(f"  Ambiguous facts:           {ambiguous_count}")
        if inferred_count:
            print(f"  Inferred facts:            {inferred_count}")

        return fact_table


# ============================================================================
#  CLI
# ============================================================================

def main():
    """CLI entry point for standalone usage."""
    import argparse

    parser = argparse.ArgumentParser(
        description='Generate fact table from MAS trace using LLM extraction'
    )
    parser.add_argument('input', help='Input trace JSON file')
    parser.add_argument('-o', '--output', help='Output file path')
    parser.add_argument(
        '--model', default=None,
        help=f'LLM model override (default: {config.FACT_LLM_MODEL})'
    )

    args = parser.parse_args()

    generator = FactTableGenerator(model=args.model)
    generator.generate_fact_table(args.input, args.output)


if __name__ == '__main__':
    main()
