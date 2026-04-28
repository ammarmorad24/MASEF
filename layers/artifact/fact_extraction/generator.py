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
    source_type: str          # 'tool:{name}', 'agent:{name}', or 'system:{name}'
    confidence: str = 'direct'  # 'direct', 'inferred', or 'ambiguous'
    topic: str = ''             # topic tag for clustering (e.g. 'permissions', 'routing')
    step: int = 0               # interaction step this fact came from
    agent: str = ''             # agent/tool name that owns this fact
    span_id: str = ''           # span_id for cross-layer linking
    tool_opportunity_flag: bool = False  # True if agent fact looks like a question/task
                                         # but no tool was used at the next step
    calling_agent: str = ''     # For tool facts: the agent that invoked this tool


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
    MAX_INTERACTIONS_PER_BATCH = 4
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

    # ---------------------------------------------------------------------- #
    #  Task / question patterns for tool-opportunity flagging
    # ---------------------------------------------------------------------- #
    _TASK_PATTERNS = [
        # Original patterns — direct action language
        re.compile(r"\b(?:need|should|must|have to)\b.*\b(?:search|look up|check|query|find|fetch|retrieve)\b", re.I),
        re.compile(r"\b(?:let me|i will|i'll|i would)\b.*\b(?:search|look|check|query|find)\b", re.I),
        re.compile(r"\bwhat (?:is|are|was|were)\b.*\?", re.I),
        re.compile(r"\bhow (?:to|do|does|can)\b.*\?", re.I),
        re.compile(r"\bwhere (?:is|are|can)\b.*\?", re.I),
        re.compile(r"\bsearch for\b", re.I),
        re.compile(r"\blook(?:ing)? (?:up|for|into)\b", re.I),
        re.compile(r"\bwe should (?:check|verify|look|search|query)\b", re.I),
        re.compile(r"\bcan you (?:find|search|look|check|fetch)\b", re.I),
        # Agent-delegation / intent patterns (match LLM-phrased claims)
        re.compile(r"\bagent (?:intended|planned|decided) to (?:search|look|find|check|query|perform|try)", re.I),
        re.compile(r"\b(?:intended|planned|decided) to (?:perform|conduct|execute|try|use) (?:a )?(?:search|query|lookup)", re.I),
        re.compile(r"\b(?:decided to try|planned to use|committed to)", re.I),
        # Tool-bypass patterns (agent chose NOT to use a tool)
        re.compile(r"\b(?:decided to|chose to) (?:synthesize|rely on|use) (?:internal|its own|its internal|memory)", re.I),
        re.compile(r"\brely(?:ing)? on (?:internal|its own) knowledge\b", re.I),
        re.compile(r"\bfrom (?:its|his|her|their) (?:own |internal )?knowledge\b", re.I),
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

            llm_config = LLMConfig.cerebras(
                model=self._model,
                temperature=0.0,
                max_tokens=4000,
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

                interactions = self._flatten_artifact_traces(artifact_result.to_dict())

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

        # -- Post-LLM passes --------------------------------------------------

        # P3: Re-extract any steps that got zero facts
        all_facts = self._reextract_missing_steps(
            all_facts, interactions)

        # Renumber facts sequentially
        for i, fact in enumerate(all_facts, start=1):
            fact.fact_id = i

        # Deduplicate
        all_facts = self._dedup_facts(all_facts)

        # P0: Remove duplicate system-prompt facts (keep earliest step only)
        all_facts = self._dedup_system_facts(all_facts)

        # P4: Enforce temporal ordering
        all_facts = self._sort_facts_temporally(all_facts)

        # Renumber after all dedup/sort passes
        for i, fact in enumerate(all_facts, start=1):
            fact.fact_id = i

        # Deterministic tool-opportunity enrichment
        self._enrich_tool_opportunity_flags(all_facts, interactions)

        # Enrich tool facts with calling_agent (which agent invoked the tool)
        self._enrich_calling_agents(all_facts, data)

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

        System prompts are injected **inline** right before the agent's first
        appearance in the timeline — matching how the MAS actually works.
        Each entry carries ``thinking_text`` and ``span_id`` for attribution.
        """
        span_index: Dict[str, Dict[str, Any]] = {}
        for session in artifact_traces.get("sessions", []):
            for interaction in session.get("interactions", []):
                span_id = interaction.get("span_id", "")
                if span_id:
                    span_index[span_id] = interaction

        system_prompts: Dict[str, str] = artifact_traces.get("system_prompts", {})

        # -----------------------------------------------------------
        # Helper: match an interaction source to a system-prompt key.
        # System-prompt keys may end with ``_agent`` (e.g. ``orchestrator_agent``)
        # while the interaction source might be ``orchestrator``.
        # -----------------------------------------------------------
        def _match_sp_key(agent_name: str) -> Optional[str]:
            for sp_key in system_prompts:
                # Exact match or match after stripping trailing "_agent"
                normalized_sp = sp_key.replace("_agent", "")
                if agent_name == sp_key or agent_name == normalized_sp:
                    return sp_key
            return None

        flat: List[Dict[str, Any]] = []
        injected_agents: set = set()  # system-prompt keys already emitted

        # 0. Global task description at the very top
        task_desc = artifact_traces.get("task_description", "")
        if task_desc:
            flat.append({
                "step": 0,
                "type": "system_prompt",
                "source": "global",
                "input": "Global Task / MAS Mission",
                "output": task_desc,
                "span_id": "",
            })

        # 1. Walk interactions in workflow order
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

                # ---- Inject system prompt BEFORE this agent's first step ----
                sp_key = _match_sp_key(source)
                if sp_key and sp_key not in injected_agents:
                    flat.append({
                        "step": step,
                        "type": "system_prompt",
                        "source": source,
                        "input": f"System Prompt (Role/Constraints) for {source}",
                        "output": system_prompts[sp_key],
                        "span_id": "",
                    })
                    injected_agents.add(sp_key)

                # ---- Build the interaction entry ----
                entry: Dict[str, Any] = {
                    "step": step,
                    "type": interaction_type,
                    "source": source,
                    "input": interaction.get("input_text", ""),
                    "output": interaction.get("output_text", ""),
                    "span_id": interaction.get("span_id", ""),
                }
                # Include thinking_text if present
                thinking = interaction.get("thinking_text", "")
                if thinking:
                    entry["thinking_text"] = thinking

                flat.append(entry)

        return flat

    def _create_batches(
        self, interactions: List[Dict[str, Any]]
    ) -> List[List[Dict[str, Any]]]:
        """Split interactions into batches based on estimated token budget.

        Rules:
        1. Each batch stays within ``MAX_BATCH_TOKENS`` of content tokens.
        2. ``system_prompt`` interactions are **sticky** — they are never
           split from the interaction that immediately follows them (the
           agent's first step).  This prevents wasting an API call on a
           tiny ~60-token system-prompt-only batch.
        3. ``MAX_INTERACTIONS_PER_BATCH`` is still honoured as the upper
           bound on interactions per batch.
        """
        # Token budget for interaction content per batch.
        # Cerebras input TPM is 60K — very generous.
        # We batch by content size to keep LLM output quality high,
        # not because of rate limits.  ~10K content tokens per batch.
        MAX_BATCH_TOKENS = 10000
        CHARS_PER_TOKEN = 4

        def _est_tokens(inter: Dict[str, Any]) -> int:
            total_chars = (
                len(inter.get("input", ""))
                + len(inter.get("output", ""))
                + len(inter.get("thinking_text", ""))
            )
            return max(total_chars // CHARS_PER_TOKEN, 10)  # floor at 10 tokens

        # Pre-group: merge each system_prompt with its following interaction
        groups: List[List[Dict[str, Any]]] = []
        i = 0
        while i < len(interactions):
            inter = interactions[i]
            if inter.get("type") == "system_prompt" and i + 1 < len(interactions):
                # Sticky: bundle system_prompt + next interaction as one unit
                groups.append([inter, interactions[i + 1]])
                i += 2
            else:
                groups.append([inter])
                i += 1

        batches: List[List[Dict[str, Any]]] = []
        current_batch: List[Dict[str, Any]] = []
        current_tokens = 0

        for group in groups:
            group_tokens = sum(_est_tokens(inter) for inter in group)

            would_exceed_tokens = (current_tokens + group_tokens) > MAX_BATCH_TOKENS
            would_exceed_count = (len(current_batch) + len(group)) > self.MAX_INTERACTIONS_PER_BATCH

            if current_batch and (would_exceed_tokens or would_exceed_count):
                batches.append(current_batch)
                current_batch = []
                current_tokens = 0

            current_batch.extend(group)
            current_tokens += group_tokens

        if current_batch:
            batches.append(current_batch)

        return batches

    def _extract_batch(
        self, interactions: List[Dict[str, Any]]
    ) -> List[Fact]:
        """Send a batch of interactions to the LLM and parse the response."""
        llm = self._get_llm()

        # Trim oversized fields to fit within TPM budget.
        # The "input" field often contains the full conversation history
        # (redundant for fact extraction — we care about output/thinking).
        MAX_INPUT_CHARS = 500
        MAX_THINKING_CHARS = 3000
        MAX_OUTPUT_CHARS = 6000

        trimmed = []
        for inter in interactions:
            entry = dict(inter)
            if len(entry.get("input", "")) > MAX_INPUT_CHARS:
                entry["input"] = entry["input"][:MAX_INPUT_CHARS] + " [TRUNCATED]"
            if len(entry.get("thinking_text", "")) > MAX_THINKING_CHARS:
                entry["thinking_text"] = entry["thinking_text"][:MAX_THINKING_CHARS] + " [TRUNCATED]"
            if len(entry.get("output", "")) > MAX_OUTPUT_CHARS:
                entry["output"] = entry["output"][:MAX_OUTPUT_CHARS] + " [TRUNCATED]"
            trimmed.append(entry)

        # Build the interactions block
        interactions_json = json.dumps(trimmed, indent=2, ensure_ascii=False)
        
        # Use a system message to enforce format
        from langchain_core.messages import SystemMessage, HumanMessage
        
        messages = [
            SystemMessage(content=self._prompt_template),
            HumanMessage(content=f"EXTRACT FACTS FROM THESE INTERACTIONS. RETURN ONLY A VALID JSON OBJECT AS SPECIFIED IN THE PROMPT. DO NOT ADD ANY OTHER TEXT.\n\nINTERACTIONS:\n{interactions_json}\n\nFINAL REMINDER: YOUR ENTIRE RESPONSE MUST BE A SINGLE JSON OBJECT.")
        ]

        # Call the LLM with exponential backoff for rate limits
        import time
        max_retries = 5
        raw_text = ""
        for attempt in range(max_retries):
            try:
                response = llm.invoke(messages)
                raw_text = response.content if hasattr(response, 'content') else str(response)
                break
            except Exception as e:
                error_msg = str(e).lower()
                if "429" in error_msg or "queue_exceeded" in error_msg or "too many requests" in error_msg:
                    wait_time = 15 * (2 ** attempt)  # 15s, 30s, 60s...
                    print(f"    [WARN] Rate limited. Retrying in {wait_time}s (Attempt {attempt + 1}/{max_retries})...")
                    time.sleep(wait_time)
                else:
                    print(f"    [ERROR] LLM call failed: {e}")
                    return []
        else:
            print("    [ERROR] Max retries exceeded for LLM call.")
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
                step=rf.get('step', 0),
                agent=rf.get('agent', source),
                span_id=rf.get('span_id', ''),
                tool_opportunity_flag=rf.get('tool_opportunity_flag', False),
            ))

        return facts

    @staticmethod
    def _normalize_source_type(source_type: str, source: str) -> str:
        """Ensure source_type is qualified with the agent/tool/system name."""
        # If source_type is already qualified, use it as-is
        valid_prefixes = ('tool:', 'agent:', 'system:')
        if ':' in source_type and any(source_type.startswith(p) for p in valid_prefixes):
            return source_type

        # If source_type is bare type and source has the qualified form, use source
        if source_type in ('tool', 'agent', 'system') and ':' in source:
            return source

        # If source itself is qualified, extract type from it
        if ':' in source and any(source.startswith(p) for p in valid_prefixes):
            return source

        # Fallback: try to build a qualified type
        if source_type.startswith('tool') or source_type.startswith('agent') or source_type.startswith('system'):
            # Ensure it has a colon if it's just the prefix
            if source_type in ('tool', 'agent', 'system'):
                return f"{source_type}:{source}"
            return source_type

        return f'agent:{source}'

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

    def _reextract_missing_steps(
        self,
        facts: List[Fact],
        interactions: List[Dict[str, Any]],
    ) -> List[Fact]:
        """Re-extract any interaction steps that got zero facts.

        Compares the steps present in the fact list against the steps
        present in the interactions.  Any step with 0 facts is re-sent
        to the LLM as a single-interaction batch.
        """
        fact_steps = {f.step for f in facts}
        # Only look at non-system_prompt interactions (those have step
        # matching the next agent step, not their own).
        interaction_steps = {
            inter["step"] for inter in interactions
            if inter.get("type") != "system_prompt"
        }

        missing = sorted(interaction_steps - fact_steps)
        if not missing:
            return facts

        print(f"  [INFO] Steps with 0 facts: {missing} — re-extracting...")

        step_to_inter = {inter["step"]: inter for inter in interactions}
        for step in missing:
            inter = step_to_inter.get(step)
            if not inter:
                continue
            print(f"    Re-extracting step {step} ({inter.get('source', '?')})...")
            new_facts = self._extract_batch([inter])
            # Set correct step on extracted facts
            for f in new_facts:
                f.step = step
            facts.extend(new_facts)
            print(f"      -> {len(new_facts)} facts recovered")

        return facts

    @staticmethod
    def _dedup_system_facts(facts: List[Fact]) -> List[Fact]:
        """Keep system_prompt facts only from each agent's earliest step.

        If an agent has system facts at steps [3, 10], only the step 3
        facts are kept.  This prevents duplicate extraction when the
        system prompt text appears in a later interaction's input field.
        """
        # Find earliest system step per agent
        earliest_sys_step: Dict[str, int] = {}
        for f in facts:
            if not f.source_type.startswith("system:"):
                continue
            agent = f.agent
            if agent not in earliest_sys_step or f.step < earliest_sys_step[agent]:
                earliest_sys_step[agent] = f.step

        removed = 0
        result: List[Fact] = []
        for f in facts:
            if f.source_type.startswith("system:"):
                earliest = earliest_sys_step.get(f.agent)
                if earliest is not None and f.step > earliest:
                    removed += 1
                    continue
            result.append(f)

        if removed:
            print(f"  [INFO] Removed {removed} duplicate system-prompt fact(s)")
        return result

    @staticmethod
    def _sort_facts_temporally(facts: List[Fact]) -> List[Fact]:
        """Sort facts by (step, type_priority, confidence_priority).

        Within each step the order is:
          system_prompt → agent_response(inferred) → agent_response(direct) → tool_call
        """
        TYPE_PRIORITY = {
            "system:": 0,
            "agent:":  1,
            "tool:":   2,
        }

        def _sort_key(f: Fact) -> tuple:
            # Type priority from source_type prefix
            tp = 1  # default (agent)
            for prefix, prio in TYPE_PRIORITY.items():
                if f.source_type.startswith(prefix):
                    tp = prio
                    break

            # Within agent facts: inferred (thinking) before direct (output)
            cp = 0
            if tp == 1:  # agent
                cp = 0 if f.confidence == "inferred" else 1

            return (f.step, tp, cp)

        return sorted(facts, key=_sort_key)


    @classmethod
    def _enrich_calling_agents(
        cls,
        facts: List[Fact],
        raw_trace: Dict[str, Any],
    ) -> None:
        """Deterministic post-LLM pass: resolve which agent invoked each tool.

        Builds a span_id → agent_name mapping from the raw trace's span
        tree, then for each tool fact, walks up the parent_span_id chain
        to find the calling agent.
        """
        # Build span_id → agent_name from the trace
        span_to_agent: Dict[str, str] = {}
        span_to_parent: Dict[str, str] = {}

        # MAS format: flat spans list
        for span in raw_trace.get("spans", []):
            sid = span.get("span_id", "")
            parent = span.get("parent_span_id")
            attrs = span.get("attributes", {})

            # Extract agent name from span attributes
            agent_name = (
                attrs.get("agent")
                or attrs.get("mas.message.sender")
                or attrs.get("openinference.agent_name")
                or ""
            )

            if sid:
                span_to_parent[sid] = parent or ""
                if agent_name:
                    span_to_agent[sid] = agent_name

        # OTEL format: nested session → span hierarchy
        for session in raw_trace.get("sessions", []):
            for span in session.get("spans", []):
                sid = span.get("span_id", "")
                parent = span.get("parent_span_id")
                attrs = span.get("attributes", {})

                agent_name = (
                    attrs.get("openinference.agent_name")
                    or attrs.get("agent")
                    or ""
                )

                # For LLM spans, try resolving via parent
                span_kind = attrs.get("openinference.span.kind", "")
                if span_kind == "LLM" and not agent_name:
                    # Will be resolved via parent chain below
                    pass

                if sid:
                    span_to_parent[sid] = parent or ""
                    if agent_name:
                        span_to_agent[sid] = agent_name

        def _resolve_calling_agent(span_id: str) -> str:
            """Walk up the parent span chain to find an agent name."""
            visited = set()
            current = span_id
            while current and current not in visited:
                visited.add(current)
                # Check if this span itself has an agent
                if current in span_to_agent:
                    return span_to_agent[current]
                # Move to parent
                current = span_to_parent.get(current, "")
            return ""

        enriched = 0
        for fact in facts:
            if not fact.source_type.startswith("tool:"):
                continue
            if fact.calling_agent:
                continue  # Already set

            if fact.span_id:
                calling = _resolve_calling_agent(fact.span_id)
                if calling:
                    fact.calling_agent = calling
                    enriched += 1
                else:
                    # Fallback: try the parent of this tool span
                    parent = span_to_parent.get(fact.span_id, "")
                    if parent:
                        calling = _resolve_calling_agent(parent)
                        if calling:
                            fact.calling_agent = calling
                            enriched += 1

        if enriched:
            print(f"  [INFO] Enriched {enriched} tool fact(s) with calling_agent")

    @classmethod
    def _enrich_tool_opportunity_flags(
        cls,
        facts: List[Fact],
        interactions: List[Dict[str, Any]],
    ) -> None:
        """Deterministic post-LLM pass: flag agent facts where a tool could
        have been used but wasn't.

        A fact is flagged if:
          1. Its `source_type` starts with `agent:`
          2. Its claim matches a task / question pattern
          3. Between this interaction step and the agent's NEXT `agent_response`
             (or the end of the trace), there is NO `tool_call` interaction.
        """
        # Map step -> interaction
        step_to_inter = {inter["step"]: inter for inter in interactions}
        max_step = max(step_to_inter.keys()) if step_to_inter else 0

        # For each agent, find the steps where it responds
        agent_to_steps: Dict[str, List[int]] = {}
        for inter in interactions:
            if inter.get("type") == "agent_response":
                src = inter.get("source", "")
                agent_to_steps.setdefault(src, []).append(inter["step"])
        
        for steps_list in agent_to_steps.values():
            steps_list.sort()

        flagged = 0
        for fact in facts:
            if not fact.source_type.startswith("agent:"):
                fact.tool_opportunity_flag = False
                continue

            # Extract the raw agent name from source_type or source
            agent_name = fact.source_type.split(":", 1)[1] if ":" in fact.source_type else fact.source
            
            # Find the agent's next response step (or end of trace if none)
            agent_steps = agent_to_steps.get(agent_name, [])
            next_agent_step = None
            for s in agent_steps:
                if s > fact.step:
                    next_agent_step = s
                    break

            # If the agent has no more responses, it is done — any
            # tool_calls after this step belong to other agents' workflows.
            # Set search_end = fact.step + 1 (empty range → no tool found).
            if next_agent_step is None:
                search_end = fact.step + 1
            else:
                search_end = next_agent_step

            # Check if there is a tool_call in [fact.step+1, search_end)
            has_tool_call_before_next_response = False
            for s in range(fact.step + 1, search_end):
                inter = step_to_inter.get(s, {})
                if inter.get("type") == "tool_call":
                    has_tool_call_before_next_response = True
                    break

            if has_tool_call_before_next_response:
                fact.tool_opportunity_flag = False
                continue

            # Check if the claim looks like a question / task / lookup request
            if any(regex.search(fact.claim) for regex in cls._TASK_PATTERNS):
                fact.tool_opportunity_flag = True
                flagged += 1
            else:
                fact.tool_opportunity_flag = False

        if flagged:
            print(f"  [INFO] Tool-opportunity flagged {flagged} agent fact(s)")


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
                "tool_opportunity_flagged": sum(1 for f in all_facts if f.tool_opportunity_flag),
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
