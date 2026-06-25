"""
Trace-Direct Claim Extraction
==============================
Replaces LLM-based fact extraction with deterministic sentence splitting
from artifact_layer_traces.json, plus an optional light LLM polish pass
for code→pseudocode conversion and compound→atomic splitting.

Pipeline:
  1. Parse interactions → sentence-split (thinking_text + output_text)
  2. Filter boilerplate via embedding similarity to system prompts
  3. Embedding-based dedup within each agent
  4. (Optional) Light LLM polish: code→pseudocode, compound→atomic
  5. Output synthetic fact_table dict (same schema as LLM-extracted)
"""

from __future__ import annotations

import json
import re
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
#  Sentence splitting
# ---------------------------------------------------------------------------

# Abbreviations that should NOT trigger sentence splits
_ABBREVIATIONS = re.compile(
    r'\b(?:vs|e\.g|i\.e|etc|approx|Dr|Mr|Mrs|Ms|Prof|Sr|Jr|Fig|No|Vol|dept|est)\.$',
    re.IGNORECASE,
)

_SENTENCE_BOUNDARY = re.compile(
    r'(?<=[.!?])'
    r'(?:\s+|\n+|$)'
    r'(?=[A-Z0-9"\'\-(]|\Z)',
)

_CODE_FENCE = re.compile(r'```[\s\S]*?```', re.MULTILINE)
_JSON_BLOCK = re.compile(r'\{[\s\S]*?\}', re.MULTILINE)
_MARKDOWN_HEADER = re.compile(r'^#{1,6}\s+', re.MULTILINE)
_MARKDOWN_BULLET = re.compile(r'^[\s]*[-*+]\s+', re.MULTILINE)
_MARKDOWN_NUMBERED = re.compile(r'^[\s]*\d+\.\s+', re.MULTILINE)
_BOLD_ITALIC = re.compile(r'\*{1,3}(.*?)\*{1,3}')
_WHITESPACE_COLLAPSE = re.compile(r'\s{2,}')

_MIN_CLAIM_CHARS = 20
_MAX_CLAIM_CHARS = 500


def _extract_code_blocks(text: str) -> Tuple[str, List[str]]:
    """Extract code blocks from text, replacing them with placeholders.

    Returns the cleaned text and the list of extracted code strings.
    """
    codes = []

    def _replacer(m):
        code = m.group(0)
        codes.append(code)
        return f" [CODE_BLOCK_{len(codes) - 1}] "

    cleaned = _CODE_FENCE.sub(_replacer, text)
    return cleaned, codes


def _clean_markdown(text: str) -> str:
    """Strip markdown formatting while preserving sentence structure."""
    text = _MARKDOWN_HEADER.sub('', text)
    text = _MARKDOWN_BULLET.sub('', text)
    text = _MARKDOWN_NUMBERED.sub('', text)
    text = _BOLD_ITALIC.sub(r'\1', text)
    text = text.replace('\n', ' ')
    text = _WHITESPACE_COLLAPSE.sub(' ', text)
    return text.strip()


def _sentence_split(text: str) -> List[str]:
    """Split text into sentences, handling markdown and edge cases."""
    if not text or not text.strip():
        return []

    text, code_blocks = _extract_code_blocks(text)
    text = _clean_markdown(text)

    raw_sentences = _SENTENCE_BOUNDARY.split(text)

    # Re-merge fragments split on abbreviations (vs., e.g., etc.)
    merged = []
    for s in raw_sentences:
        s = s.strip()
        if not s:
            continue
        if merged and _ABBREVIATIONS.search(merged[-1]):
            merged[-1] = merged[-1] + " " + s
        else:
            merged.append(s)

    sentences = []
    for s in merged:
        s = s.strip()
        if not s:
            continue

        placeholder_match = re.search(r'\[CODE_BLOCK_(\d+)\]', s)
        if placeholder_match:
            idx = int(placeholder_match.group(1))
            if idx < len(code_blocks):
                code_content = code_blocks[idx].strip('` \n')
                lang_line = code_content.split('\n', 1)
                if len(lang_line) > 1 and len(lang_line[0]) < 20:
                    code_content = lang_line[1]
                prefix = re.sub(r'\[CODE_BLOCK_\d+\].*', '', s).strip()
                if prefix:
                    sentences.append(f"{prefix} [CODE: {code_content}]")
                else:
                    sentences.append(f"[CODE: {code_content}]")
            continue

        if len(s) < _MIN_CLAIM_CHARS:
            continue
        if len(s) > _MAX_CLAIM_CHARS:
            sub_parts = s.split(';')
            for part in sub_parts:
                part = part.strip()
                if len(part) >= _MIN_CLAIM_CHARS:
                    sentences.append(part if part.endswith('.') else part + '.')
            continue

        if not s.endswith(('.', '!', '?')):
            s += '.'
        sentences.append(s)

    return sentences


# ---------------------------------------------------------------------------
#  Trace parsing
# ---------------------------------------------------------------------------

_WRAPPER_AGENT_RE = re.compile(r"^(Step_\d+|Final_Decision)$", re.IGNORECASE)


def _is_real_agent(name: str) -> bool:
    """True for genuine participant agents; False for CHAIN wrapper spans
    (Step_N, Final_Decision) that are never actual tool callers."""
    return bool(name) and not _WRAPPER_AGENT_RE.match(name)


def _resolve_tool_agent(
    interaction: dict,
    cross_link_index: dict,
    parent_to_agent: Dict[str, str],
    ordered_agents: List[Tuple[int, str]],
) -> str:
    """Resolve which agent called a tool.

    A tool span and its calling agent's message span are usually *siblings*
    under the same parent step wrapper, so a direct parent->agent lookup often
    misses. Resolution order:
      1. Direct  — the tool's parent span *is* the agent message span.
      2. Sibling — the tool shares its parent step with the calling agent.
      3. Fallback — the most recent real agent at or before the tool's step.
    """
    parent = interaction.get("parent_span_id", "")

    # 1. Direct: parent span is the agent message span.
    if parent and parent in cross_link_index:
        source = cross_link_index[parent].get("source", "")
        if source.startswith("agent:"):
            name = source.split(":", 1)[1]
            if _is_real_agent(name):
                return name

    # 2. Sibling: tool and calling agent share the same parent step wrapper.
    if parent and parent in parent_to_agent:
        return parent_to_agent[parent]

    # 3. Fallback: most recent real agent up to this tool's step.
    step = interaction.get("step", 0)
    preceding = [a for s, a in ordered_agents if s <= step]
    if preceding:
        return preceding[-1]

    return "unknown"


def _normalize_agent_name(key: str) -> str:
    """Strip common suffixes like '_agent' from system prompt keys."""
    for suffix in ("_agent", "_Agent", "Agent"):
        if key.endswith(suffix) and len(key) > len(suffix):
            return key[: -len(suffix)]
    return key


def _parse_interactions(traces_data: dict) -> Tuple[
    Dict[str, List[str]],
    Dict[str, List[int]],
    List[dict],
    Dict[str, List[str]],
    List[str],
]:
    """Parse trace interactions into per-agent sentences, tool facts, and system facts.

    Returns:
        agent_sentences: {agent_name: [sentences]}
        agent_sentence_steps: {agent_name: [step_number]} — parallel to agent_sentences
        tool_interactions: [{claim, agent, step, span_id, output_text}]
        system_sentences: {agent_name: [sentences]}
        agent_order: [agent_names in appearance order]
    """
    sessions = traces_data.get("sessions", [])
    cross_link = traces_data.get("cross_link_index", {})
    system_prompts = traces_data.get("system_prompts", {})

    agent_sentences: Dict[str, List[str]] = {}
    agent_sentence_steps: Dict[str, List[int]] = {}
    tool_interactions: List[dict] = []
    agent_order: List[str] = []

    # Pre-index agent message spans so tool calls can be attributed to the real
    # agent that owns their parent step (a tool is a sibling of the agent
    # message under the same step wrapper, not a child of the message itself).
    parent_to_agent: Dict[str, str] = {}
    ordered_agents: List[Tuple[int, str]] = []
    for session in sessions:
        for ix in session.get("interactions", []):
            src = ix.get("source", "")
            if ix.get("interaction_type") == "agent_response" and src.startswith("agent:"):
                name = src.split(":", 1)[1]
                if _is_real_agent(name):
                    parent = ix.get("parent_span_id", "")
                    if parent:
                        parent_to_agent.setdefault(parent, name)
                    ordered_agents.append((ix.get("step", 0), name))
    ordered_agents.sort(key=lambda x: x[0])

    for session in sessions:
        for ix in session.get("interactions", []):
            step = ix.get("step", 0)
            ix_type = ix.get("interaction_type", "")
            source = ix.get("source", "")

            if ix_type == "agent_response" and source.startswith("agent:"):
                agent = source.split(":", 1)[1]

                if agent not in agent_sentences:
                    agent_sentences[agent] = []
                    agent_sentence_steps[agent] = []
                    agent_order.append(agent)

                thinking = ix.get("thinking_text", "") or ""
                output = ix.get("output_text", "") or ""
                combined = f"{thinking}\n\n{output}".strip()

                for sent in _sentence_split(combined):
                    agent_sentences[agent].append(sent)
                    agent_sentence_steps[agent].append(step)

            elif ix_type == "tool_call" and source.startswith("tool:"):
                tool_name = source.split(":", 1)[1]
                output = (ix.get("output_text", "") or "").strip()
                agent = _resolve_tool_agent(ix, cross_link, parent_to_agent, ordered_agents)

                if output:
                    tool_interactions.append({
                        "claim": output[:_MAX_CLAIM_CHARS],
                        "agent": agent,
                        "tool_name": tool_name,
                        "step": step,
                        "span_id": ix.get("span_id", ""),
                        "output_text": output,
                    })

    system_sentences: Dict[str, List[str]] = {}
    for key, prompt in system_prompts.items():
        agent = _normalize_agent_name(key)
        sents = _sentence_split(prompt)
        if sents:
            system_sentences[agent] = sents

    return agent_sentences, agent_sentence_steps, tool_interactions, system_sentences, agent_order


# ---------------------------------------------------------------------------
#  Boilerplate filtering
# ---------------------------------------------------------------------------

def _filter_boilerplate(
    agent_sentences: Dict[str, List[str]],
    system_sentences: Dict[str, List[str]],
    embed_fn,
    threshold: float = 0.85,
    agent_steps: Optional[Dict[str, List[int]]] = None,
) -> Tuple[Dict[str, List[str]], Optional[Dict[str, List[int]]]]:
    """Remove agent sentences that are too similar to system prompt sentences or conversational filler."""
    # First, run fast regex to drop conversational routing (e.g. asking another agent)
    turn_routing_patterns = [
        re.compile(r"^(?:@?[A-Za-z0-9_]+)[,\s]+(?:do you have|would you like|what are your|can you)\b", re.IGNORECASE),
        re.compile(r"what do you think[,\s]+(?:@?[A-Za-z0-9_]+)\??$", re.IGNORECASE),
        re.compile(r"^(?:i am|this is) (?:agent|the) [a-z0-9_]+[,\s]+(?:specializing|and i|ready to)", re.IGNORECASE),
        re.compile(r"^(?:hello|hi|greetings|welcome).{0,50}team", re.IGNORECASE)
    ]

    regex_filtered_sentences = {}
    regex_filtered_steps = {} if agent_steps is not None else None
    
    for agent, sents in agent_sentences.items():
        kept_sents = []
        kept_steps = []
        steps_list = agent_steps.get(agent, []) if agent_steps else []
        for i, sent in enumerate(sents):
            is_routing = any(p.search(sent) for p in turn_routing_patterns)
            if not is_routing:
                kept_sents.append(sent)
                if steps_list:
                    kept_steps.append(steps_list[i])
        
        regex_filtered_sentences[agent] = kept_sents
        if regex_filtered_steps is not None:
            regex_filtered_steps[agent] = kept_steps

    agent_sentences = regex_filtered_sentences
    if agent_steps is not None:
        agent_steps = regex_filtered_steps

    # Build list of sentences to filter against using embeddings
    all_filter_sents = []
    
    # 1. System prompt sentences
    for sents in system_sentences.values():
        all_filter_sents.extend(sents)

    # 2. Conversational anchors (meta-talk, turn-routing, introductions)
    conversational_anchors = [
        "I'd love to hear your thoughts on this.",
        "What do you think about this analysis?",
        "Please let me know if you agree.",
        "I am ready to proceed with the next step.",
        "Let's analyze this step by step.",
        "Here is my detailed solution.",
        "I have evaluated the options.",
        "Do you have any additional insights?",
        "We have assembled a great team today to answer questions and solve tasks.",
        "I will now verify the proposals and provide a final synthesis.",
        "I agree with the previous assessment.",
        "As an AI agent, my goal is to...",
        "Let me pass this to the next agent.",
        "Waiting for the next speaker.",
        "Here is the code I will execute.",
        "Would you like to confirm if you have any additional frameworks?",
        "Do you have any insights on this?",
        "I will pass this to the next agent."
    ]
    all_filter_sents.extend(conversational_anchors)

    if not all_filter_sents:
        return agent_sentences, agent_steps

    filter_emb = embed_fn(all_filter_sents)

    filtered = {}
    filtered_steps = {} if agent_steps is not None else None
    for agent, sents in agent_sentences.items():
        if not sents:
            filtered[agent] = []
            if filtered_steps is not None:
                filtered_steps[agent] = []
            continue

        agent_emb = embed_fn(sents)
        steps_list = agent_steps.get(agent, []) if agent_steps else []

        filter_norm = filter_emb / (np.linalg.norm(filter_emb, axis=1, keepdims=True) + 1e-10)
        agent_norm = agent_emb / (np.linalg.norm(agent_emb, axis=1, keepdims=True) + 1e-10)
        sim_matrix = agent_norm @ filter_norm.T
        max_sim = sim_matrix.max(axis=1)

        kept_sents = []
        kept_steps = []
        for i, (s, sim) in enumerate(zip(sents, max_sim)):
            if sim < threshold:
                kept_sents.append(s)
                if steps_list:
                    kept_steps.append(steps_list[i])

        filtered[agent] = kept_sents
        if filtered_steps is not None:
            filtered_steps[agent] = kept_steps

    return filtered, filtered_steps


# ---------------------------------------------------------------------------
#  Embedding-based deduplication
# ---------------------------------------------------------------------------

def _dedup_sentences(
    sentences: List[str],
    embed_fn,
    threshold: float = 0.95,
    steps: Optional[List[int]] = None,
) -> Tuple[List[str], Optional[List[int]]]:
    """Remove near-duplicate sentences within a list, keeping first occurrence."""
    if len(sentences) < 2:
        return sentences, steps

    emb = embed_fn(sentences)
    norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10
    emb_n = emb / norms

    keep = []
    keep_steps = [] if steps is not None else None
    kept_indices = []
    for i, sent in enumerate(sentences):
        if not kept_indices:
            keep.append(sent)
            if keep_steps is not None and steps:
                keep_steps.append(steps[i])
            kept_indices.append(i)
            continue

        kept_emb = emb_n[kept_indices]
        sim = emb_n[i] @ kept_emb.T
        if sim.max() < threshold:
            keep.append(sent)
            if keep_steps is not None and steps:
                keep_steps.append(steps[i])
            kept_indices.append(i)

    return keep, keep_steps


# ---------------------------------------------------------------------------
#  Light LLM polish
# ---------------------------------------------------------------------------

def _load_polish_prompt() -> str:
    """Load the polish prompt from the txt file."""
    prompt_path = os.path.join(os.path.dirname(__file__), "polish_prompt.txt")
    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()


def _polish_claims_with_llm(
    agent_claims: Dict[str, List[str]],
    llm,
    max_retries: int = 3,
    chunk_size: int = 20,
) -> Dict[str, List[str]]:
    """Run light LLM polish on claims per agent. Falls back to unpolished on error."""
    import time

    prompt = _load_polish_prompt()
    # Inter-chunk delay to respect provider RPM limits. Configurable via env
    # (MASEF_POLISH_SLEEP seconds); default 4s. Set to 0 to disable.
    sleep_between = float(os.environ.get("MASEF_POLISH_SLEEP", "4"))
    polished = {}
    for agent, claims in agent_claims.items():
        if not claims:
            polished[agent] = claims
            continue

        agent_polished = []
        for i in range(0, len(claims), chunk_size):
            chunk = claims[i:i + chunk_size]
            chunk_success = False

            for attempt in range(max_retries):
                try:
                    batch = json.dumps(chunk, ensure_ascii=False)
                    
                    if hasattr(llm, "stream"):
                        print("      [LLM] Streaming response (including reasoning)...")
                        full_content = ""
                        for response_chunk in llm.stream([
                            {"role": "system", "content": prompt},
                            {"role": "user", "content": batch},
                        ]):
                            # Some APIs send reasoning in additional_kwargs
                            reasoning = response_chunk.additional_kwargs.get("reasoning_content", "")
                            if reasoning:
                                print(f"\033[90m{reasoning}\033[0m", end="", flush=True)
                            
                            content = response_chunk.content
                            if content:
                                print(f"\033[36m{content}\033[0m", end="", flush=True)
                                full_content += content
                        print() # Newline after stream
                        text = full_content
                    else:
                        response = llm.invoke([
                            {"role": "system", "content": prompt},
                            {"role": "user", "content": batch},
                        ])
                        raw_content = response.content if hasattr(response, "content") else response
                        if isinstance(raw_content, list):
                            text = "".join(
                                part.get("text", "") if isinstance(part, dict) else str(part)
                                for part in raw_content
                            )
                        elif not isinstance(raw_content, str):
                            text = str(raw_content)
                        else:
                            text = raw_content

                    parsed = _parse_json_array(text)
                    if parsed and len(parsed) == len(chunk):
                        # Flatten the list of lists while keeping track of sub-items
                        flattened_chunk = []
                        for sublist in parsed:
                            if isinstance(sublist, list):
                                flattened_chunk.append([str(s) for s in sublist])
                            else:
                                flattened_chunk.append([str(sublist)])
                        agent_polished.extend(flattened_chunk)
                        chunk_success = True
                    else:
                        print(f"      [WARN] LLM polish length mismatch for {agent} (chunk {i//chunk_size + 1}): expected {len(chunk)}, got {len(parsed) if parsed else 0}. Falling back to unpolished chunk.")
                        print(f"      [DEBUG PARSED TEXT]: {repr(text)}")
                        agent_polished.extend([[c] for c in chunk])
                        chunk_success = True
                    break
                except Exception as e:
                    error_msg = str(e).lower()
                    is_transient = any(kw in error_msg for kw in ["429", "rate", "queue", "too many", "504", "deadline", "timeout", "resource_exhausted"])
                    if attempt < max_retries - 1 and is_transient:
                        wait = 25 * (attempt + 1)
                        print(f"      [WARN] LLM delay for {agent} (chunk {i//chunk_size + 1}), retrying in {wait}s (attempt {attempt + 1}/{max_retries})...")
                        time.sleep(wait)
                    else:
                        print(f"      [WARN] LLM polish failed for {agent} (chunk {i//chunk_size + 1}): {e}")
                        agent_polished.extend(chunk)
                        chunk_success = True
                        break
            
            # Respect RPM limits (configurable via MASEF_POLISH_SLEEP)
            if chunk_success and sleep_between > 0 and i + chunk_size < len(claims):
                time.sleep(sleep_between)

        polished[agent] = agent_polished

    return polished


def _parse_json_array(text: str) -> List[str]:
    """Extract a JSON array from LLM response text."""
    text = text.strip()
    bracket_start = text.find('[')
    bracket_end = text.rfind(']')
    if bracket_start != -1 and bracket_end > bracket_start:
        try:
            return json.loads(text[bracket_start:bracket_end + 1])
        except json.JSONDecodeError:
            pass

    fence_match = re.search(r'```(?:json)?\s*(.*?)```', text, re.DOTALL)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    return []


# ---------------------------------------------------------------------------
#  Main extraction function
# ---------------------------------------------------------------------------

def extract_claims_from_traces(
    traces_data: dict,
    scorer=None,
    llm=None,
    boilerplate_threshold: float = 0.85,
    dedup_threshold: float = 0.95,
) -> dict:
    """Extract claims from artifact_layer_traces.json deterministically.

    Args:
        traces_data: Loaded artifact_layer_traces.json dict.
        scorer: FactScorer instance (used for embeddings via _embed_sentences).
        llm: Optional LangChain LLM instance for the polish pass.
        boilerplate_threshold: Cosine similarity threshold for filtering system echoes.
        dedup_threshold: Cosine similarity threshold for dedup.

    Returns:
        Dict in the same schema as fact_table.json, compatible with
        build_agent_fact_chains() in mas.py.
    """
    agent_sentences, agent_sentence_steps, tool_interactions, system_sentences, agent_order = (
        _parse_interactions(traces_data)
    )

    _cached_mm = None

    def embed_fn(texts):
        nonlocal _cached_mm
        if scorer is not None:
            return scorer._embed_sentences(texts)
        if _cached_mm is None:
            from layers.artifact.processing.models import ModelManager
            _cached_mm = ModelManager()
        return _cached_mm.get_sentence_model().encode(texts, convert_to_numpy=True, show_progress_bar=False)

    total_pre_filter = sum(len(s) for s in agent_sentences.values())

    if system_sentences:
        agent_sentences, agent_sentence_steps = _filter_boilerplate(
            agent_sentences, system_sentences, embed_fn,
            threshold=boilerplate_threshold,
            agent_steps=agent_sentence_steps,
        )

    total_post_boilerplate = sum(len(s) for s in agent_sentences.values())

    for agent in agent_sentences:
        agent_sentences[agent], deduped_steps = _dedup_sentences(
            agent_sentences[agent], embed_fn, threshold=dedup_threshold,
            steps=agent_sentence_steps.get(agent),
        )
        if deduped_steps is not None:
            agent_sentence_steps[agent] = deduped_steps

    total_post_dedup = sum(len(s) for s in agent_sentences.values())

    if llm is not None:
        print("      [LLM] Running light polish pass...")
        # Since polish_prompt now strictly enforces a 1:1 mapping, 
        # we can just use the original steps directly.
        agent_sentences = _polish_claims_with_llm(agent_sentences, llm)
        # agent_sentence_steps remains completely unchanged!

    total_final = sum(len(s) for s in agent_sentences.values())

    # Build fact_table-compatible output — temporal order: system → agent/tool interleaved
    agent_facts = []
    for agent in agent_order:
        sents = agent_sentences.get(agent, [])
        steps = agent_sentence_steps.get(agent, [])
        for i, claim_group in enumerate(sents):
            step = steps[i] if i < len(steps) else 0
            # claim_group is a list of strings (split from the original claim)
            if not isinstance(claim_group, list):
                claim_group = [claim_group]
            for claim in claim_group:
                agent_facts.append({
                    "claim": claim,
                    "source": agent,
                    "source_type": f"agent:{agent}",
                    "confidence": "direct",
                    "topic": "",
                    "step": step,
                    "agent": agent,
                    "span_id": "",
                    "group_idx": f"{agent}_{i}"  # Used to assign same fact_id
                })

    agent_facts.sort(key=lambda x: x["step"])

    tool_facts = []
    for ti in tool_interactions:
        tool_facts.append({
            "claim": ti["claim"],
            "source": ti["tool_name"],
            "source_type": f"tool:{ti['tool_name']}",
            "confidence": "direct",
            "topic": "",
            "step": ti["step"],
            "agent": ti["agent"],
            "span_id": ti.get("span_id", ""),
        })
        
    tool_facts.sort(key=lambda x: x["step"])

    # System facts: one entry per agent, deduped across agents by claim text.
    # step=-1 so they sort before all agent/tool facts (which start at step >= 1).
    system_facts = []
    seen_system_claims: set = set()
    for agent in agent_order:  # emit in workflow order
        for claim in system_sentences.get(agent, []):
            if claim not in seen_system_claims:
                seen_system_claims.add(claim)
                system_facts.append({
                    "claim": claim,
                    "source": agent,
                    "source_type": f"system:{agent}",
                    "confidence": "direct",
                    "topic": "",
                    "step": -1,
                    "agent": agent,
                    "span_id": "",
                })
    # Also include agents not in agent_order (agents that never responded)
    for agent, sents in system_sentences.items():
        if agent not in agent_order:
            for claim in sents:
                if claim not in seen_system_claims:
                    seen_system_claims.add(claim)
                    system_facts.append({
                        "claim": claim,
                        "source": agent,
                        "source_type": f"system:{agent}",
                        "confidence": "direct",
                        "topic": "",
                        "step": -1,
                        "agent": agent,
                        "span_id": "",
                    })

    # Temporal order: system (step=-1) → agent+tool interleaved by step
    chronological = sorted(agent_facts + tool_facts, key=lambda x: x["step"])
    ordered_all = system_facts + chronological

    fact_id = 0
    last_group = None
    for fact in ordered_all:
        current_group = fact.get("group_idx", id(fact))
        if current_group != last_group:
            fact_id += 1
            last_group = current_group
        fact["fact_id"] = fact_id
        fact.pop("group_idx", None)

    result = {
        "run_id": traces_data.get("sessions", [{}])[0].get("trace_id", ""),
        "task": traces_data.get("task_description", ""),
        "generated_at": datetime.now().isoformat(),
        "trace_format": traces_data.get("trace_format", ""),
        "extraction_mode": "trace_direct",
        "extraction_model": "deterministic" if llm is None else "deterministic+llm_polish",
        "summary": {
            "total_facts": len(ordered_all),
            "tool_facts_count": len(tool_facts),
            "agent_facts_count": len(agent_facts),
            "system_facts_count": len(system_facts),
            "pre_filter_count": total_pre_filter,
            "post_boilerplate_count": total_post_boilerplate,
            "post_dedup_count": total_post_dedup,
            "final_count": total_final,
        },
        "tool_facts": tool_facts,
        "agent_facts": agent_facts,
        "system_facts": system_facts,
        "all_facts": ordered_all,
    }

    print(f"      [OK] Trace-direct extraction: {total_pre_filter} raw → "
          f"{total_post_boilerplate} (boilerplate) → {total_post_dedup} (dedup) → "
          f"{total_final} final agent claims")
    print(f"           + {len(tool_facts)} tool facts, {len(system_facts)} system facts")

    return result