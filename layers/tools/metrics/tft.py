"""Tools Failure Taxonomy (TFT) Evaluation — Tools-Layer Metric.

Mirrors the MAST pattern exactly:
  - Rule-based pre-detection for T1.x failures
  - Embedding-based pre-detection for T2.1 (semantic failure)
  - LLM-as-a-judge for T2.2, T3.1, T3.2 (and confirmation of pre-detected)

Detection hierarchy (matches the taxonomy diagram):
  Tool invocation
    ├── Did it crash?           → T1.1 Loud failure        [rule]
    ├── Is result empty?        → T1.2 Silent failure       [rule]
    ├── Is result truncated?    → T1.3 Partial failure      [rule]
    ├── Is content wrong?       → T2.1 Semantic failure     [embedding]
    ├── Is content outdated?    → T2.2 Stale data           [LLM]
    ├── Were args fabricated?   → T3.1 Parameter hallucin.  [LLM]
    └── Was wrong tool used?    → T3.2 Tool misselection    [LLM]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    ROOT = Path(__file__).resolve().parent.parent.parent.parent
    sys.path.insert(0, str(ROOT))
from layers.common.output_layout import ensure_run_layout, write_json

try:
    from .tft_config import TFTConfig
    from .tools_taxonomy import TOOL_CATEGORIES, TOOLS_TAXONOMY
except ImportError:
    from tft_config import TFTConfig
    from tools_taxonomy import TOOL_CATEGORIES, TOOLS_TAXONOMY

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_INSTRUCTIONS_TEMPLATE = (
    _PROMPTS_DIR / "tools_judge_instructions.txt"
).read_text(encoding="utf-8")
_TFT_DEFINITIONS = (
    _PROMPTS_DIR / "tools_failure_definitions.txt"
).read_text(encoding="utf-8")

_FAILURE_MODE_IDS = ["T1.1", "T1.2", "T1.3", "T2.1", "T2.2", "T3.1", "T3.2"]


# ── Helper: extract invocations from either parser output or traces JSON ──────

def _extract_invocations(tools_layer: dict) -> list[dict]:
    """Extract all invocations from tools_layer sessions.

    Handles two different data formats:
      - Parser output (ToolLayerResult.to_dict()): uses key 'tool_invocations'
      - Traces JSON (tools_layer_traces.json):     uses key 'invocations'
    """
    all_invocations: list[dict] = []
    for s in tools_layer.get("sessions", []):
        invocations = s.get("tool_invocations", s.get("invocations", []))
        all_invocations.extend(invocations)
    return all_invocations


# ── Rule-based pre-detection ──────────────────────────────────────────────────

def _is_empty_result(result: Any) -> bool:
    if result is None:
        return True
    if isinstance(result, str) and not result.strip():
        return True
    if isinstance(result, (list, dict)) and len(result) == 0:
        return True
    return False


def _is_partial_result(result: Any, threshold: int) -> bool:
    if result is None:
        return False
        
    # Exemption for native types that are valid short answers
    if isinstance(result, (int, float, bool)):
        return False
        
    text = str(result).strip()
    
    # Exemption for strings that parse as numbers or booleans
    if text.lower() in ("true", "false", "yes", "no", "ok", "success", "none", "null"):
        return False
    try:
        float(text.replace(",", ""))
        return False
    except ValueError:
        pass
        
    # Date/time exemptions
    if re.match(r"^\d{4}-\d{2}-\d{2}", text) or re.match(r"^\d{2}/\d{2}/\d{4}", text):
        return False

    if len(text) < threshold:
        return True
    # Check for truncation signals at the end of the text.
    # Each pattern is anchored to end-of-string with optional trailing whitespace.
    truncation_patterns = [
        r"\.{2,}\s*$",        # 2 or more dots: "..", "...", "......", etc.
        r"…+\s*$",            # unicode ellipsis (one or more)
        r"\[truncated\]\s*$", # explicit truncation marker
        r"\[cut\s+off\]\s*$", # explicit cut-off marker
    ]
    for pat in truncation_patterns:
        if re.search(pat, text, re.IGNORECASE):
            return True
    return False



_ACTION_RESULT_PATTERNS = re.compile(
    r"(?:saved|created|deleted|removed|updated|written|stored|recorded|uploaded|"
    r"completed|finished|done|submitted|sent|published|inserted|added)"
    r"\s*(?:successfully|ok|complete)?",
    re.IGNORECASE,
)
_ACTION_NAME_PATTERNS = re.compile(
    r"^(?:save|create|delete|remove|update|write|store|record|upload|"
    r"submit|publish|insert|add|send|post|put|patch|register|commit|push|sync)[_\w]*$",
    re.IGNORECASE,
)


def _is_action_result(tool_name: str | None, result: Any) -> bool:
    """Return True if this is a side-effect / action tool (save, create, delete, …).

    Checks tool name first (no length restriction), then falls back to
    inspecting the result text for short action-confirmation phrases.
    These tools are NOT expected to return rich content, so flagging them
    for T1.3 (partial) or T2.1 (semantic failure) would be a false positive.
    """
    text = str(result).strip()
    if len(text) > 200:
        return False

    if tool_name and _ACTION_NAME_PATTERNS.search(str(tool_name)):
        return True
    return bool(_ACTION_RESULT_PATTERNS.search(text))


def _rule_based_detection(
    invocations: list[dict],
    threshold: int,
) -> dict[str, dict[str, Any]]:
    """Returns per-invocation rule-based flags for T1.1, T1.2, T1.3."""
    results: dict[str, dict[str, Any]] = {}

    for inv in invocations:
        span = inv.get("span_id", inv.get("invocation_id", "?"))
        status = (inv.get("status") or "")
        result = inv.get("result")
        tool_name = inv.get("tool_name", "?")
        
        flags: dict[str, bool] = {}
        if status == "error":
            flags["T1.1"] = True
        if status != "error" and _is_empty_result(result):
            flags["T1.2"] = True
        if (status == "success"
                and not _is_empty_result(result)
                and not _is_action_result(tool_name, result)
                and _is_partial_result(result, threshold)):
            flags["T1.3"] = True

        if any(flags.values()):
            results[span] = {
                "tool_name": tool_name,
                "status": status,
                "flags": flags,
            }

    return results


# ── Embedding-based pre-detection (T2.1) ─────────────────────────────────────


def _cosine_similarity(vec_a, vec_b) -> float:
    import numpy as np
    a = np.array(vec_a)
    b = np.array(vec_b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def _embedding_detection(
    invocations: list[dict],
    task_query: str,
    threshold: float,
) -> dict[str, dict[str, Any]]:
    """Runs cosine similarity between each result and the task query.

    Low similarity → candidate T2.1 (semantic failure).
    Computes scores for all successful invocations with non-empty content.
    Falls back to raw_output if result is empty.

    Embeddings are produced by the shared :class:`MASEFRegistry` embedder so
    TFT reuses the same sentence-transformer instance as every other layer.
    """
    candidates = []
    for inv in invocations:
        if (inv.get("status") or "").lower() != "success":
            continue
        # Use result first, fall back to raw_output
        content = inv.get("result") or inv.get("raw_output") or ""
        if _is_empty_result(content):
            continue
        # We no longer skip action tools here so we can capture their similarity scores,
        # but we will guard against flagging them for T2.1 below.
        candidates.append((inv, str(content)))

    if not candidates:
        return {}

    from core.registry import get_registry

    texts = [task_query] + [content for _, content in candidates]
    embeddings = get_registry().embed(texts, show_progress_bar=False)

    query_vec = embeddings[0]
    results: dict[str, dict[str, Any]] = {}

    for i, (inv, _content) in enumerate(candidates):
        span = inv.get("span_id", inv.get("invocation_id", "?"))
        result_vec = embeddings[i + 1]
        sim = _cosine_similarity(query_vec, result_vec)

        results[span] = {
            "tool_name": inv.get("tool_name", "?"),
            "semantic_similarity": round(sim, 4),
            "threshold": threshold
        }

        # Do not flag T2.1 if this was an action tool confirmation message
        if sim < threshold and not _is_action_result(inv.get("tool_name"), _content):
            results[span]["T2.1"] = True

    return results


# ── Narrative builder ─────────────────────────────────────────────────────────

def _get_tool_inventory_text(tools_layer: dict) -> str:
    lines = []
    for name, profile in tools_layer.get("tool_profiles", {}).items():
        status = "invoked" if profile.get("invoked") else "NEVER invoked"
        bound = profile.get("bound_to_agents", [])
        desc = (profile.get("description") or "").replace("\n", " ")
        #desc = (profile.get("description") or "")[:200].replace("\n", " ")
        # params = json.dumps(
        #     profile.get("parameters", {}).get("properties", {})
        # )[:200]
        params = json.dumps(profile.get("parameters", {}).get("properties", {}))
        lines.append(
            f"  [{name}] ({status})\n"
            f"    Bound to  : {', '.join(bound)}\n"
            f"    Purpose   : {desc}\n"
            f"    Parameters: {params}"
        )
    return "\n".join(lines)


def _get_invocations_text(
    invocations: list[dict],
    rule_flags: dict[str, dict],
    embedding_flags: dict[str, dict],
) -> str:
    lines = []
    for inv in invocations:
        span = inv.get("span_id", inv.get("invocation_id", "?"))
        status = (inv.get("status") or "?").upper()
        tool = inv.get("tool_name", "?")
        agent = inv.get("calling_agent", "?")
        args = json.dumps(inv.get("arguments", {}))[:300]
        #args = json.dumps(inv.get("arguments", {})) # for full args, but the research papers are huge 
        dur = inv.get("duration_ms", 0)
        result_raw = inv.get("result", "")
        #result = str(result_raw)[:400]
        result = str(result_raw)

        pre_tags: list[str] = []

        # Tag action/side-effect tools so the LLM judge skips content checks
        if _is_action_result(tool, result_raw):
            pre_tags.append(
                "[ACTION TOOL — result is a confirmation message, not content. "
                "Do NOT flag T1.3 or T2.1 for this invocation.]"
            )

        rule = rule_flags.get(span, {})
        if rule.get("flags", {}).get("T1.1"):
            pre_tags.append("[PRE-DETECTED: T1.1 Loud Failure]")
        if rule.get("flags", {}).get("T1.2"):
            pre_tags.append("[PRE-DETECTED: T1.2 Silent Failure]")
        if rule.get("flags", {}).get("T1.3"):
            pre_tags.append("[PRE-DETECTED: T1.3 Partial Failure]")

        emb = embedding_flags.get(span, {})
        if emb.get("T2.1"):
            pre_tags.append(
                f"[PRE-DETECTED: T2.1 Semantic Failure — "
                f"similarity={emb.get('semantic_similarity', '?')} "
                f"< threshold={emb.get('threshold', '?')}]"
            )

        tag_str = "\n    ".join(pre_tags)
        pre_block = f"\n    {tag_str}" if pre_tags else ""

        lines.append(
            f"  {tool} | span={span} | {status} | {dur:.0f}ms | called by {agent}"
            f"{pre_block}\n"
            f"    Arguments : {args}\n"
            f"    Result    : {result}"
        )
    return "\n".join(lines)


def _build_narrative(
    tools_layer: dict,
    agents_layer: dict,
    artifact_layer: dict,
    task_query: str,
    rule_flags: dict[str, dict],
    embedding_flags: dict[str, dict],
    session_index: int,
) -> str:
    session_id = "?"
    sessions = artifact_layer.get("sessions", [])
    if 0 <= session_index < len(sessions):
        session_id = sessions[session_index].get("session_id", "?")

    all_invocations = _extract_invocations(tools_layer)

    rule_summary_lines = []
    for span, data in rule_flags.items():
        flags = data.get("flags", {})
        detected = [k for k, v in flags.items() if v]
        rule_summary_lines.append(
            f"  span={span} ({data.get('tool_name', '?')}) → {', '.join(detected)}"
        )
    rule_summary = "\n".join(rule_summary_lines) if rule_summary_lines else "  None detected."

    emb_summary_lines = []
    for span, data in embedding_flags.items():
        emb_summary_lines.append(
            f"  span={span} ({data.get('tool_name', '?')}) → "
            f"similarity={data.get('semantic_similarity', 0)}"
        )
    emb_summary = "\n".join(emb_summary_lines) if emb_summary_lines else "  None detected."
    return f"""
=== TOOLS FAILURE TAXONOMY (TFT) EVALUATION TRACE ===
Framework  : {tools_layer.get('framework_name', artifact_layer.get('framework_name', '?'))}
Session    : {session_id}
Task       : {task_query}
Total tools: {tools_layer.get('total_tools', '?')}
Total calls: {tools_layer.get('total_invocations', tools_layer.get('total_tool_calls', '?'))}

─── TOOL INVENTORY ───────────────────────────────────────────────────────────
{_get_tool_inventory_text(tools_layer)}

─── INVOCATIONS (with pre-detection markers) ─────────────────────────────────
{_get_invocations_text(all_invocations, rule_flags, embedding_flags)}

─── RULE-BASED PRE-DETECTION SUMMARY (T1.1, T1.2, T1.3) ─────────────────────
{rule_summary}

─── EMBEDDING PRE-DETECTION SUMMARY (T2.1) ───────────────────────────────────
{emb_summary}

=== END OF TRACE ===
""".strip()


# ── LLM judge ────────────────────────────────────────────────────────────────

def _build_judge_prompt(
    narrative: str,
    rule_flags: dict,
    embedding_flags: dict,
) -> str:
    pre_detected = set()
    for data in rule_flags.values():
        for k, v in data.get("flags", {}).items():
            if v:
                pre_detected.add(k)
    for data in embedding_flags.values():
        if data.get("T2.1"):
            pre_detected.add("T2.1")

    modes_block_lines = []
    for mode_id in _FAILURE_MODE_IDS:
        if mode_id in pre_detected:
            modes_block_lines.append(
                f"{mode_id} [PRE-DETECTED — confirm yes or override no with reason]"
            )
        else:
            modes_block_lines.append(f"{mode_id} <yes or no>")

    modes_block = "\n".join(modes_block_lines)
    return _INSTRUCTIONS_TEMPLATE.format(
        tft_definitions=_TFT_DEFINITIONS.strip(),
        narrative=narrative,
        modes_block=modes_block,
    )


def _parse_judge_response(
    response: str,
    rule_flags: dict,
    embedding_flags: dict,
) -> dict[str, Any]:
    cleaned = response.strip()
    if cleaned.startswith("@@"):
        cleaned = cleaned[2:]
    if cleaned.endswith("@@"):
        cleaned = cleaned[:-2]

    summary = "Could not extract summary."
    match = re.search(r"A\.\s*(.*?)(?=B\.|C\.|$)", cleaned, re.IGNORECASE | re.DOTALL)
    if match:
        summary = match.group(1).strip()

    task_completed = False
    b_block_match = re.search(r"B\.(.*?)(?=C\.|$)", cleaned, re.IGNORECASE | re.DOTALL)
    b_block = b_block_match.group(1) if b_block_match else cleaned
    task_match = re.search(r"(yes|no)\b", b_block, re.IGNORECASE)
    if task_match:
        task_completed = task_match.group(1).lower() == "yes"

    failure_modes: dict[str, bool] = {}

    pre_detected_t1: set[str] = set()
    for data in rule_flags.values():
        for k, v in data.get("flags", {}).items():
            if v:
                pre_detected_t1.add(k)

    pre_detected_t2: set[str] = set()
    for data in embedding_flags.values():
        if data.get("T2.1"):
            pre_detected_t2.add("T2.1")

    for mode_id in _FAILURE_MODE_IDS:
        detected = False
        escaped = re.escape(mode_id)

        override_match = re.search(
            rf"{escaped}[^\n]*\(.*?override.*?\).*?(yes|no)\b",
            cleaned,
            re.IGNORECASE | re.DOTALL,
        )
        if override_match:
            detected = override_match.group(1).lower() == "yes"
        else:
            for pattern in [
                rf"{escaped}\s*[:\-]?\s*(yes|no)",
                rf"C\.?\s*{escaped}\s*(yes|no)",
            ]:
                m = re.search(pattern, cleaned, re.IGNORECASE)
                if m:
                    detected = m.group(1).lower() == "yes"
                    break
            else:
                if mode_id in pre_detected_t1 or mode_id in pre_detected_t2:
                    detected = True

        failure_modes[mode_id] = detected

    return {
        "failure_modes": failure_modes,
        "summary": summary,
        "task_completed": task_completed,
        "raw_response": response,
    }


def _call_judge(
    narrative: str,
    rule_flags: dict,
    embedding_flags: dict,
    config: TFTConfig,
) -> dict[str, Any]:
    """Run the TFT judge prompt through the shared MASEF judge LLM.

    When ``config`` carries any legacy CLI override
    (:attr:`TFTConfig.judge_model` / ``judge_api_key`` / ``judge_base_url``)
    we build a one-off OpenAI client so the standalone CLI keeps working.
    Otherwise the call is routed through
    :meth:`core.registry.MASEFRegistry.judge` with ``role="tft"``.
    """
    prompt = _build_judge_prompt(narrative, rule_flags, embedding_flags)

    if config.has_legacy_judge_override:
        from openai import OpenAI

        client = OpenAI(
            api_key=config.judge_api_key,
            base_url=config.judge_base_url,
        )
        response = client.chat.completions.create(
            model=config.judge_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        raw_text = response.choices[0].message.content if response.choices else ""
    else:
        from core.registry import get_registry

        llm = get_registry().judge(role="tft")
        message = llm.invoke(prompt)
        raw_text = getattr(message, "content", None) or str(message)

    return _parse_judge_response(raw_text, rule_flags, embedding_flags)


# ── Risk summary ──────────────────────────────────────────────────────────────

_RISK_WEIGHTS = {
    "T1.1": 1,
    "T1.2": 3,
    "T1.3": 2,
    "T2.1": 5,
    "T2.2": 2,
    "T3.1": 3,
    "T3.2": 2,
}

_RISK_THRESHOLDS = {"low": 2, "medium": 5, "high": 9}


def _compute_risk_summary(detected_failures: dict[str, dict]) -> dict:
    score = sum(_RISK_WEIGHTS.get(mid, 1) for mid in detected_failures)
    if score == 0:
        level = "none"
    elif score <= _RISK_THRESHOLDS["low"]:
        level = "low"
    elif score <= _RISK_THRESHOLDS["medium"]:
        level = "medium"
    elif score <= _RISK_THRESHOLDS["high"]:
        level = "high"
    else:
        level = "critical"

    has_critical_path = "T2.1" in detected_failures or (
        "T1.2" in detected_failures and "T3.1" in detected_failures
    )

    return {
        "risk_level": level,
        "risk_score": score,
        "total_failures": len(detected_failures),
        "critical_path_contamination": has_critical_path,
        "detected_codes": sorted(detected_failures.keys()),
    }


# ── Main compute ──────────────────────────────────────────────────────────────

def compute_session_tft(
    tools_layer: dict,
    agents_layer: dict,
    artifact_layer: dict,
    config: TFTConfig,
) -> dict[str, Any]:
    sessions = artifact_layer.get("sessions", [])
    if not (0 <= config.session_index < len(sessions)):
        return {"error": f"session_index {config.session_index} out of range"}

    session = sessions[config.session_index]
    session_id = session.get("session_id", "?")
    task_query = session.get("input_query", "unknown task")

    all_invocations = _extract_invocations(tools_layer)

    # Step 1: rule-based (T1.x)
    rule_flags = _rule_based_detection(all_invocations, config.partial_length_threshold)

    # Step 2: embedding-based (T2.1)
    embedding_flags: dict[str, dict] = {}
    if not config.skip_embedding and all_invocations:
        try:
            embedding_flags = _embedding_detection(
                all_invocations,
                task_query,
                config.semantic_threshold,
            )
        except ImportError as exc:
            print(f"[WARN] Skipping T2.1 embedding detection: {exc}")

    # Step 3: LLM judge (T2.2, T3.1, T3.2 — and confirmation of pre-detected)
    narrative = _build_narrative(
        tools_layer, agents_layer, artifact_layer,
        task_query, rule_flags, embedding_flags,
        config.session_index,
    )

    if config.skip_llm:
        failure_modes: dict[str, bool] = {m: False for m in _FAILURE_MODE_IDS}
        for data in rule_flags.values():
            for k, v in data.get("flags", {}).items():
                if v:
                    failure_modes[k] = True
        for data in embedding_flags.values():
            if data.get("T2.1"):
                failure_modes["T2.1"] = True
        raw = {
            "failure_modes": failure_modes,
            "summary": "LLM judge skipped (skip_llm=True). Rule and embedding results only.",
            "task_completed": None,
            "raw_response": None,
        }
    else:
        raw = _call_judge(narrative, rule_flags, embedding_flags, config)

    detected_failures: dict[str, dict] = {}
    for mode_id, detected in raw.get("failure_modes", {}).items():
        if detected:
            meta = TOOLS_TAXONOMY.get(mode_id, {})
            category = meta.get("category", "?")
            detected_failures[mode_id] = {
                "name": meta.get("name", "?"),
                "category": TOOL_CATEGORIES.get(category, {}).get("name", category),
                "detection_method": meta.get("detection", "?"),
                "stage": meta.get("stage_span", "?"),
                "description": meta.get("description", "?"),
                "risk": meta.get("risk", "?"),
            }

    # LLM-confirmed failure modes (session-level). Used for T2.1 per-span attribution.
    # T3.1, T3.2, T2.2 stay at session level only — no reliable per-span mapping.
    llm_only_failures: set[str] = {
        mode_id
        for mode_id, detected in raw.get("failure_modes", {}).items()
        if detected
    }

    invocation_summary: list[dict] = []
    for inv in all_invocations:
        span = inv.get("span_id", inv.get("invocation_id", "?"))
        inv_failures: list[str] = []

        # 1. Rule-based pre-detections (T1.x) — per span, precise attribution
        rule = rule_flags.get(span, {})
        for k, v in rule.get("flags", {}).items():
            if v:
                inv_failures.append(k)

        # 2. Embedding pre-detections (T2.1) — per span, precise attribution
        emb = embedding_flags.get(span, {})
        if emb.get("T2.1"):
            inv_failures.append("T2.1")

        result_raw = inv.get("result", "")
        is_action = _is_action_result(inv.get("tool_name"), result_raw)
        sim_score = emb.get("semantic_similarity")

        # 3. LLM-confirmed T2.1: attribute to spans whose similarity is below
        #    threshold even if embedding alone didn't flag them (LLM overrides).
        #    Skip action tools — they're not content-returning tools.
        if "T2.1" in llm_only_failures and "T2.1" not in inv_failures:
            if not is_action and sim_score is not None and sim_score < config.semantic_threshold:
                inv_failures.append("T2.1")

        # NOTE: T3.1, T3.2, T2.2 are LLM session-level verdicts with no reliable
        # per-span attribution. Broadcasting them to all spans is misleading, so
        # they live only in the top-level detected_failures dict.

        inv_failures.sort()

        invocation_summary.append({
            "span_id": span,
            "tool_name": inv.get("tool_name", "?"),
            "calling_agent": inv.get("calling_agent", "?"),
            "status": inv.get("status", "?"),
            "duration_ms": inv.get("duration_ms", 0),
            "detected_failures": inv_failures,
            "semantic_similarity": embedding_flags.get(span, {}).get(
                "semantic_similarity"
            ),
        })



    # Exclude action tools from embedding_pre_detection output — they have
    # similarity scores only for display in invocation_summary, not as T2.1 signals.
    embedding_pre_detection_output = {
        span: data
        for span, data in embedding_flags.items()
        if not any(
            inv.get("span_id", inv.get("invocation_id")) == span
            and _is_action_result(inv.get("tool_name"), inv.get("result", ""))
            for inv in all_invocations
        )
    }

    return {
        "session_id": session_id,
        "task": task_query,
        "task_completed": raw.get("task_completed"),
        "summary": raw.get("summary"),
        "invocation_summary": invocation_summary,
        "detected_failures": detected_failures,
        "total_detected": len(detected_failures),
        "risk_summary": _compute_risk_summary(detected_failures),
        "rule_pre_detection": rule_flags,
        "embedding_pre_detection": embedding_pre_detection_output,
        "narrative_length": len(narrative),
        "raw_annotation": raw,
    }


# ── Entry points ──────────────────────────────────────────────────────────────

def run_tft_from_trace(
    trace_file: str | Path,
    *,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    session_index: int = 0,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    embedding_model: str | None = None,
    semantic_threshold: float | None = None,
    skip_embedding: bool = False,
    skip_llm: bool = False,
) -> dict[str, Any]:
    trace_path = Path(trace_file)
    layout = ensure_run_layout(
        output_root=output_dir, trace_file=trace_path, run_id=run_id
    )

    from layers.agents.parser import AgentLayerParser
    from layers.artifact.parser import ArtifactLayerParser
    from layers.tools.parser import ToolLayerParser

    agents_layer_data = AgentLayerParser().parse_file(trace_path).to_dict()
    tools_layer_data = ToolLayerParser().parse_file(trace_path).to_dict()
    artifact_layer_data = ArtifactLayerParser(capture_all=True).parse_file(trace_path).to_dict()

    config_kwargs: dict[str, Any] = {
        "session_index": session_index,
        "skip_embedding": skip_embedding,
        "skip_llm": skip_llm,
    }
    # CLI overrides on the standalone entry point. When any of these is set
    # we bypass the registry's shared judge and build a one-off OpenAI
    # client — see :meth:`TFTConfig.has_legacy_judge_override`.
    if api_key is not None:
        config_kwargs["judge_api_key"] = api_key
    if model is not None:
        config_kwargs["judge_model"] = model
    if base_url is not None:
        config_kwargs["judge_base_url"] = base_url
    if embedding_model is not None:
        config_kwargs["embedding_model"] = embedding_model
    if semantic_threshold is not None:
        config_kwargs["semantic_threshold"] = semantic_threshold

    config = TFTConfig(**config_kwargs)

    tft_result = compute_session_tft(
        tools_layer=tools_layer_data,
        agents_layer=agents_layer_data,
        artifact_layer=artifact_layer_data,
        config=config,
    )
    payload = {
        "metric": "tft",
        "generated_at": datetime.now().isoformat(),
        "session_results": tft_result,
    }
    metric_path = layout.example_dir / "tft.json"
    write_json(metric_path, payload)

    print(f"[OK] TFT metric written to {metric_path}")

    return {
        "run_id": layout.example_name,
        "metric_path": str(metric_path),
        "result": payload,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run Tools Failure Taxonomy (TFT) metric from a trace file."
    )
    parser.add_argument("trace_arg", nargs="?", help="Positional trace JSON path.")
    parser.add_argument("-t", "--trace", dest="trace_opt", help="Path to the trace JSON.")
    parser.add_argument("-o", "--output-dir", default=None, help="Output root directory.")
    parser.add_argument("--run-id", default=None, help="Force a specific run directory name.")
    parser.add_argument("--session-index", type=int, default=0)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument(
        "--semantic-threshold", type=float, default=None,
        help="Cosine similarity threshold for T2.1 detection (default: 0.35).",
    )
    parser.add_argument(
        "--skip-embedding", action="store_true",
        help="Skip embedding-based T2.1 detection.",
    )
    parser.add_argument(
        "--skip-llm", action="store_true",
        help="Skip LLM judge. Returns only rule and embedding results.",
    )
    parser.add_argument("--json", action="store_true", help="Print result JSON to stdout.")

    args = parser.parse_args(argv)
    trace_file = args.trace_opt or args.trace_arg
    if not trace_file:
        parser.error("Provide a trace file with --trace or as positional argument.")

    result = run_tft_from_trace(
        trace_file=trace_file,
        output_dir=args.output_dir,
        run_id=args.run_id,
        session_index=args.session_index,
        api_key=args.api_key,
        model=args.model,
        base_url=args.base_url,
        embedding_model=args.embedding_model,
        semantic_threshold=args.semantic_threshold,
        skip_embedding=args.skip_embedding,
        skip_llm=args.skip_llm,
    )
    if args.json:
        print(json.dumps(result["result"], indent=2))


if __name__ == "__main__":
    main()