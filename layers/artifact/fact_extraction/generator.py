"""
Fact Table Generator
====================
Extracts every possible fact from MAS trace JSON files using an LLM
(gpt-oss-120b via OpenRouter) for deep, context-aware fact extraction.

Pipeline:
  1. TraceFilter  -> strips raw trace to agent/tool I/O only
  2. LLM prompt   -> comprehensive FastFact-style extraction prompt
    3. LLM call     -> gpt-oss-120b processes the filtered trace
  4. Parse        -> LLM JSON response -> Fact objects -> fact table

Handles natural language, coding/math, ambiguous, and implicit facts.
"""

import json
import os
import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

from layers import config
from layers.artifact.processing import ArtifactLayerParser
from layers.artifact.models import ArtifactLayerResult


@dataclass
class Fact:
    """Represents a single extracted fact."""
    fact_id: int
    claim: str
    source: str
    source_type: str          # 'tool:{name}' or 'agent:{name}'
    confidence: str = 'direct'  # 'direct', 'inferred', or 'ambiguous'
    topic: str = ''             # topic tag for clustering (e.g. 'permissions', 'routing')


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
    NOISE_PATTERNS = (
        # Trace/instrumentation metadata
        "message id",
        "session_id",
        "run_id",
        "span_id",
        "usage_metadata",
        "tool_calls list is empty",
        "invalid_tool_calls list is empty",
        "customer_id is null",
        "customer_id",
        "completion token count",
        "prompt token count",
        "total token count",
        "reasoning token count",
        "completion tokens",
        "prompt tokens",
        "total tokens",
        "reasoning tokens",
        "token usage",
        "cost reported",
        "cost of the operation",
        "upstream inference",
        "finish reason",
        "model name used",
        "model_name",
        "content of the agent",
        "first message in the interaction",
        "second message in the interaction",
        "next_action field is set",
        "next_action is",
        "next_action was",
        "next_action to",
        "session id is",
        # Agent orchestration / routing (not domain content)
        "routed the request to",
        "routing to:",
        "routing decision",
        "set next_action to",
        "next_action to",
        "outputted the routing",
        "indicated that it is routing",
        "indicated that the request was routed",
        "output the label",
        "responded with the label",
        "the input to the agent",
        "contained a next_action field",
        "output was \"tech_tools\"",
        "output the string",
        "responded with the string",
        # Agent behavior / tool-call actions (not domain content)
        "generated a tool call",
        "made a tool call",
        "invoked search_web",
        "invoked duckduckgo",
        "called search_web",
        "called duckduckgo",
        "the agent invoked",
        "the agent called",
        "the agent used tool",
        "was used by the agent",
        "the agent performed a tool call",
        "the agent received a",
        "the agent's next_action",
        "performed a tool call to",
        "received a successful tool",
        "the tool call used",
        "the tool call produced",
        "the tool call id",
        "tool call id",
        "function name for the tool call",
        "function type",
        "the tool call was made with argument",
        "input tokens",
        "output tokens",
        # System prompt references
        "system prompt hidden",
        "system_prompt",
    )

    # ---------------------------------------------------------------------- #
    #  Orchestration regex patterns (catch broader variations)
    # ---------------------------------------------------------------------- #
    _ORCHESTRATION_REGEXES = [
        re.compile(r"the (?:agent|triage)\s+\S+\s+(?:output|set|routed|indicated)", re.I),
        re.compile(r"agent\s+\S+\s+generated\s+a\s+tool\s+call", re.I),
        re.compile(r"tool\s+\S+\s+was\s+(?:used|called|invoked)\s+by", re.I),
        re.compile(r"a\s+(?:web\s+)?search\s+was\s+performed\s+with", re.I),
        re.compile(r"the\s+agent\s+(?:made|requested)\s+a\s+(?:web\s+)?search", re.I),
        # Routing and orchestration
        re.compile(r"(?:next_action|routing|route)\s+(?:is|was|to)\s", re.I),
        re.compile(r"the\s+(?:agent|triage)\s+(?:received|routed|output)", re.I),
        re.compile(r"(?:agent|tool_call|session|customer)_id", re.I),
        # Token and cost patterns
        re.compile(r"\d+\s+(?:prompt|completion|total|reasoning)\s+tokens?", re.I),
        re.compile(r"(?:cost|token)\s+(?:is|was|of)\s", re.I),
        re.compile(r"1\.\d+e-0\d", re.I),  # Scientific notation costs
        # Tool call mechanics
        re.compile(r"tool\s+call\s+(?:id|was|used|produced)", re.I),
        re.compile(r"function\s+(?:name|type)\s+(?:for|of|was)", re.I),
        re.compile(r"chatcmpl-tool-", re.I),
    ]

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
        prompt_path = Path(__file__).parent / 'prompt.txt'
        if not prompt_path.exists():
            raise FileNotFoundError(
                f"Fact extraction prompt not found at {prompt_path}. "
                f"Please ensure prompt.txt exists."
            )
        return prompt_path.read_text(encoding='utf-8')

    def _get_llm(self):
        """Lazy-load the LLM via core/llm.py patterns."""
        if self._llm is None:
            from core.llm import LLMConfig, get_llm

            llm_config = LLMConfig.openrouter(
                model=self._model,
                temperature=0.0,
                max_tokens=None,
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
        if self._is_artifact_traces_payload(data):
            print("  Using provided artifact_layer_traces input for fact extraction")
            interactions = self._flatten_artifact_traces(data)
        else:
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

                # INJECT SYSTEM PROMPTS AS SPECIAL INTERACTIONS
                system_interactions = []
                if artifact_result.task_description:
                    system_interactions.append({
                        "step": 0,
                        "type": "system_prompt",
                        "source": "global",
                        "input": "Global Task / MAS Mission",
                        "output": artifact_result.task_description
                    })
                
                for agent_name, prompt in artifact_result.system_prompts.items():
                    system_interactions.append({
                        "step": 0,
                        "type": "system_prompt",
                        "source": agent_name,
                        "input": f"System Prompt (Role/Constraints) for {agent_name}",
                        "output": prompt
                    })
                
                # Combine system prompts at the beginning
                interactions = system_interactions + interactions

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
    def _is_artifact_traces_payload(data: Dict[str, Any]) -> bool:
        """Check whether the input is already artifact_layer_traces.json content."""
        if data.get("layer") != "artifact":
            return False
        sessions = data.get("sessions")
        if not isinstance(sessions, list):
            return False
        if not sessions:
            return True
        first_session = sessions[0]
        return isinstance(first_session, dict) and "interactions" in first_session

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
    def _is_model_source(source: str) -> bool:
        """Check if a source name looks like an LLM model (e.g. 'agent:openai/gpt-oss-20b')."""
        # Model names typically have provider/model format (contains '/')
        if '/' in source:
            return True
        # Strip prefix and check the name part
        name = source.split(':', 1)[-1] if ':' in source else source
        # Common model name patterns
        model_indicators = ('gpt-', 'gptoss', 'claude', 'gemini', 'llama', 'mistral')
        return any(indicator in name.lower() for indicator in model_indicators)

    @classmethod
    def _resolve_parent_agent(
        cls,
        interaction: Dict[str, Any],
        span_index: Dict[str, Dict[str, Any]]
    ) -> str:
        """Resolve a model-level interaction back to its parent agent name.

        Walks up the parent_span_id chain until we find a non-model agent source.
        """
        source = interaction.get("source", "")
        parent_span_id = interaction.get("parent_span_id", "")

        # Walk up the parent chain to find a real agent name
        visited = set()
        while parent_span_id and parent_span_id not in visited:
            visited.add(parent_span_id)
            parent = span_index.get(parent_span_id)
            if not parent:
                break
            parent_source = parent.get("source", "")
            if parent_source and not cls._is_model_source(parent_source):
                return parent_source
            # Continue walking up
            parent_span_id = parent.get("parent_span_id", "")

        return source  # Fallback to original

    @classmethod
    def _flatten_artifact_traces(cls, artifact_traces: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Convert artifact_layer_traces.json to LLM-compatible flat interactions.

        The traces format has:
          - span_id, source (e.g., "tool:query_database" or "agent:gpt-4o")
          - input_text, output_text

        This transforms them into the format expected by the LLM prompt:
          - step, type, source, input, output

        Model-level interactions (e.g. source="agent:openai/gpt-oss-20b") are
        resolved to their parent agent name using the cross_link_index.

        The 'agent:' / 'tool:' prefix is stripped from source so the LLM
        receives clean names like "tech_support" or "duckduckgo_search".
        """
        # Build span_id -> interaction lookup for parent resolution
        span_index: Dict[str, Dict[str, Any]] = {}
        for session in artifact_traces.get("sessions", []):
            for interaction in session.get("interactions", []):
                span_id = interaction.get("span_id", "")
                if span_id:
                    span_index[span_id] = interaction

        flat = []
        step = 0

        for session in artifact_traces.get("sessions", []):
            for interaction in session.get("interactions", []):
                step += 1
                source = interaction.get("source", "")
                interaction_type = interaction.get("interaction_type", "")

                # Resolve model-level sources to parent agent name
                if cls._is_model_source(source):
                    resolved = cls._resolve_parent_agent(interaction, span_index)
                    if resolved != source:
                        source = resolved

                # Strip agent:/tool: prefix for clean source names
                if ':' in source:
                    source = source.split(':', 1)[1]

                flat.append({
                    "step": step,
                    "type": interaction_type,
                    "source": source,
                    "input": interaction.get("input_text", ""),
                    "output": interaction.get("output_text", ""),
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

        # Build the interactions block
        interactions_json = json.dumps(interactions, indent=2, ensure_ascii=False)
        
        # Use a system message to enforce format
        from langchain_core.messages import SystemMessage, HumanMessage
        
        messages = [
            SystemMessage(content=self._prompt_template),
            HumanMessage(content=f"EXTRACT FACTS FROM THESE INTERACTIONS. RETURN ONLY A VALID JSON OBJECT AS SPECIFIED IN THE PROMPT. DO NOT ADD ANY OTHER TEXT.\n\nINTERACTIONS:\n{interactions_json}\n\nFINAL REMINDER: YOUR ENTIRE RESPONSE MUST BE A SINGLE JSON OBJECT.")
        ]

        # Call the LLM
        try:
            response = llm.invoke(messages)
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
        data = None

        if json_str:
            try:
                data = self._decode_json_payload(json_str)
                print(f"    [DEBUG] Parsed JSON keys: {list(data.keys())}")
            except json.JSONDecodeError as e:
                print(f"    [WARN] Failed to parse LLM JSON: {e}")

        # If we have no data yet (either json_str was None or parsing failed), 
        # try a ruthless regex extraction on the RAW text.
        if not data or not data.get('facts'):
            import re
            salvaged_raw = []
            # Find anything that looks like a fact-like object: {"fact_id": 1, "claim": "..."}
            # We look for "claim" as the anchor.
            fact_matches = re.finditer(r'\{[^{]*?"claim"[^{]*?\}', raw_text, re.DOTALL)
            
            for match in fact_matches:
                try:
                    # Clean the match (sometimes it has weird trailing stuff)
                    candidate = match.group(0)
                    # Simple balancer to ensure valid braces
                    if candidate.count('{') == candidate.count('}'):
                        fact_obj = json.loads(candidate)
                        salvaged_raw.append(fact_obj)
                except Exception:
                    continue
                    
            if salvaged_raw:
                print(f"    [INFO] Successfully salvaged {len(salvaged_raw)} facts via regex from raw text.")
                data = {"facts": salvaged_raw}
            else:
                if not json_str:
                    print("    [WARN] Could not find any JSON-like structure in response.")
                
                # Log the failure for debugging
                log_path = "fact_extraction_error.log"
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(f"\n\n=== FAILED RESPONSE AT {datetime.now()} ===\n")
                    f.write(raw_text)
                print(f"    [DEBUG] Logged failed response to {log_path}")
                return []

        # Extract facts from the parsed response
        raw_facts = data.get('facts', [])
        print(f"    [DEBUG] Found {len(raw_facts)} raw facts in total")
        
        facts: List[Fact] = []

        for rf in raw_facts:
            claim = rf.get('claim', '').strip()
            if not claim or len(claim) < 5:
                continue

            if self._is_noise_claim(claim):
                continue

            # Ensure claim ends with a period
            if not claim.endswith('.'):
                claim += '.'

            # Normalize source_type: ensure it's qualified (e.g. 'tool:search_web')
            source = rf.get('source', 'unknown')
            source_type = rf.get('source_type', 'agent')
            source_type = self._normalize_source_type(source_type, source)

            facts.append(Fact(
                fact_id=rf.get('fact_id', 0),
                claim=claim,
                source=source,
                source_type=source_type,
                confidence=rf.get('confidence', 'direct'),
                topic=rf.get('topic', ''),
            ))

        return facts

    @staticmethod
    def _normalize_source_type(source_type: str, source: str) -> str:
        """Ensure source_type is qualified with the agent/tool name.

        The LLM is prompted to return:
          - source: just the name (e.g. "tech_support", "duckduckgo_search")
          - source_type: qualified (e.g. "agent:tech_support", "tool:duckduckgo_search")

        If the LLM already returned a qualified source_type (contains ':'), keep it.
        If it returned bare 'tool' or 'agent', try to enrich from source.
        Otherwise, derive the type from source if possible.
        """
        # If source_type is already qualified, use it as-is
        if ':' in source_type and (source_type.startswith('tool:') or source_type.startswith('agent:')):
            return source_type

        # If source_type is bare type and source has the qualified form, use source
        if source_type in ('tool', 'agent') and ':' in source:
            return source

        # If source itself is qualified (e.g. "agent:tech_support"), extract type from it
        if ':' in source and (source.startswith('tool:') or source.startswith('agent:')):
            return source

        # Fallback: try to build a qualified type
        if source_type.startswith('tool') or source_type.startswith('agent'):
            return source_type

        return f'agent:{source_type}'

    @classmethod
    def _is_noise_claim(cls, claim: str) -> bool:
        """Drop LLM-extracted claims that are trace/orchestration metadata, not domain facts."""
        lowered = claim.lower()

        # 1. Exact substring patterns
        if any(pattern in lowered for pattern in cls.NOISE_PATTERNS):
            return True

        # 2. Routing/control-label chatter
        if "responded with the string" in lowered:
            return True

        # 3. Regex patterns for broader orchestration claim variations
        for regex in cls._ORCHESTRATION_REGEXES:
            if regex.search(lowered):
                return True

        return False

    @staticmethod
    def _extract_json_from_response(text: str) -> Optional[str]:
        """
        Extract a JSON object from the LLM response text.
        """
        text = text.strip()

        # Case 1: Markdown code fence
        if '```json' in text:
            try:
                start = text.index('```json') + 7
                end = text.index('```', start)
                return text[start:end].strip()
            except ValueError:
                pass

        # Case 2: Brute-force find the outermost braces
        first_brace = text.find('{')
        last_brace = text.rfind('}')
        
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            return text[first_brace:last_brace + 1].strip()

        # Case 3: Brute-force find the outermost brackets (if list)
        first_bracket = text.find('[')
        last_bracket = text.rfind(']')
        if first_bracket != -1 and last_bracket != -1 and last_bracket > first_bracket:
            return text[first_bracket:last_bracket + 1].strip()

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

    Uses an LLM (gpt-oss-120b:free by default) for deep, context-aware fact extraction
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

        # Split into tool, agent, and system facts
        tool_facts = [f for f in all_facts if f.source_type.startswith('tool')]
        agent_facts = [f for f in all_facts if f.source_type.startswith('agent')]
        system_facts = [f for f in all_facts if f.source_type.startswith('system')]

        print(f"Found {len(tool_facts)} tool facts, {len(agent_facts)} agent facts, {len(system_facts)} system facts")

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
                "system_facts_count": len(system_facts),
                "ambiguous_count": ambiguous_count,
                "inferred_count": inferred_count,
            },
            "tool_facts": [asdict(f) for f in tool_facts],
            "agent_facts": [asdict(f) for f in agent_facts],
            "system_facts": [asdict(f) for f in system_facts],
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
