"""Tools Failure Taxonomy (TFT) Evaluation — Tools-Layer Metric.

Detection hierarchy:
  Tool invocation
    ├── Did it crash?           → T1.1 Loud failure        [rule]
    ├── Is result empty?        → T1.2 Silent failure       [rule]
    ├── Is result truncated?    → T1.3 Partial failure      [rule]
    ├── Were args fabricated?   → T2.1 Parameter hallucin.  [LLM]
    └── Was wrong tool used?    → T2.2 Tool misselection    [LLM]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from openai import OpenAI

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

_FAILURE_MODE_IDS = ["T1.1", "T1.2", "T1.3", "T2.1", "T2.2"]
_LLM_FAILURE_MODE_IDS = ["T2.1", "T2.2"]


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
    if isinstance(result, (list, tuple)) and len(result) == 0:
        return True
        
    if isinstance(result, dict):
        if len(result) == 0:
            return True
            
        # If there's an explicit message explaining the failure/state, DO NOT treat it as empty
        has_valid_msg = any(
            k.lower() in ["message", "msg", "error", "reason", "details"] 
            and isinstance(result[k], str) 
            and len(result[k].strip()) > 0 
            for k in result.keys()
        )
        if has_valid_msg:
            return False

        # Check for wrappers like {"data": []} or {"results": {}, "status": 200}
        data_keys = [k for k in result.keys() if k.lower() not in ["status", "code", "success"]]
        if len(data_keys) > 0:
            all_empty = True
            for k in data_keys:
                val = result[k]
                if not (val is None or (isinstance(val, (list, dict, str)) and len(val) == 0)):
                    all_empty = False
                    break
            if all_empty:
                return True

    # Detect stringified JSON wrappers where data/result is empty
    if isinstance(result, str):
        text = result.strip()
        if re.search(
            r"['\"](?:result|data|content|output|results|items)['\"]\s*:\s*(?:null|None|\[\s*\]|\{\s*\})",
            text, re.IGNORECASE
        ):
            # Ignore if it has a message field
            if not re.search(r"['\"](?:message|msg|error|reason|details)['\"]\s*:", text, re.IGNORECASE):
                return True
                
    return False


def _contains_exception_message(result: Any) -> bool:
    if result is None:
        return False
    text = str(result).lower()
    # Common exception names/messages in JSON payloads
    exception_keywords = [
        "nullpointerexception",
        "internal_error",
        "internal error",
        "traceback (most recent call last)",
        "exception:",
        "runtimeerror",
        "syntaxerror",
        "fatal error"
    ]
    return any(keyword in text for keyword in exception_keywords)


def _is_partial_result(result: Any, threshold: int) -> bool:
    if result is None:
        return False
    text = str(result).strip()
    # Check for truncation signals at the end of the text.
    # Each pattern is anchored to end-of-string with optional trailing whitespace.
    #
    # NOTE: Browser OCR text commonly contains '...' in truncated UI labels
    # (e.g. "Mount Pleas...", "point ple...") which are NOT real content
    # truncations.  We only flag explicit markers like [truncated] / [cut off]
    # unconditionally.  For trailing dots we require the text to look like
    # interrupted prose (preceded by a word char, not a URL/bracket) and
    # the result to be substantial (>200 chars) so short UI snippets don't
    # trigger false positives.
    #
    # Explicit markers — always flag
    explicit_patterns = [
        r"\[truncated\]\s*$",   # explicit truncation marker
        r"\[cut\s+off\]\s*$",   # explicit cut-off marker
    ]
    for pat in explicit_patterns:
        if re.search(pat, text, re.IGNORECASE):
            return True

    # Trailing dots / ellipsis — only flag if the result looks like
    # interrupted prose content (long enough + preceded by a word char)
    if len(text) > 200:
        prose_truncation_patterns = [
            r"\w\.{3,}\s*$",  # word char followed by 3+ dots at end
            r"\w…+\s*$",      # word char followed by unicode ellipsis at end
        ]
        for pat in prose_truncation_patterns:
            if re.search(pat, text):
                return True

    return False


_ACTION_RESULT_PATTERNS = re.compile(
    r"(?:saved|created|deleted|removed|updated|written|stored|recorded|uploaded|"
    r"completed|finished|done|submitted|sent|published|inserted|added)"
    r"\s*(?:successfully|ok|complete)?",
    re.IGNORECASE,
)
_ACTION_NAME_PATTERNS = re.compile(
    r"^(?:"
    r"save|create|delete|remove|update|write|store|record|upload|"
    r"submit|publish|insert|add|send|post|put|patch|register|commit|push|sync|"
    # state-mutation tools common in telecom/retail domains
    r"toggle|reboot|reset|reseat|enable|disable|grant|revoke|clear|"
    r"activate|deactivate|set"
    r")[_\w]*$",
    re.IGNORECASE,
)


def _is_action_result(tool_name: str | None, result: Any) -> bool:
    """Return True if this is a side-effect / action tool (save, create, delete, …).

    Checks tool name first (no length restriction), then falls back to
    inspecting the result text for short action-confirmation phrases.
    These tools are NOT expected to return rich content, so flagging them
    for T1.3 (partial).
    """
    text = str(result).strip()
    _FAILURE_SIGNALS = ("failed", "failure", "error", "exception", "not found",
                        "invalid", "null result", "no result", "unavailable")
    text_lower = text.lower()
    if any(sig in text_lower for sig in _FAILURE_SIGNALS):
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
        if status.lower() == "error" or _contains_exception_message(result):
            flags["T1.1"] = True
        if not flags.get("T1.1") and _is_empty_result(result) and not _is_action_result(tool_name, result):
            flags["T1.2"] = True
        if (    not flags.get("T1.1")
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
) -> str:
    lines = []
    for inv in invocations:
        span = inv.get("span_id", inv.get("invocation_id", "?"))
        status = (inv.get("status") or "?").upper()
        tool = inv.get("tool_name", "?")
        agent = inv.get("calling_agent", "?")
        raw_args = inv.get("arguments", {})
        processed_args = {}
        for k, v in raw_args.items():
            val_str = str(v)
            if len(val_str) > 700:
                processed_args[k] = val_str[:700] + "... [TRUNCATED]"
            else:
                processed_args[k] = v
        args = json.dumps(processed_args)
        dur = inv.get("duration_ms", 0)
        result_raw = inv.get("result", "")
        result = str(result_raw)[:4000]
        if len(str(result_raw)) > 4000:
            result += "... [TRUNCATED]"

        pre_tags: list[str] = []

        # Tag action/side-effect tools so the LLM judge skips content checks
        if _is_action_result(tool, result_raw):
            pre_tags.append(
                "[ACTION TOOL — result is a confirmation/status message, not substantive content.]"
            )

        rule = rule_flags.get(span, {})
        if rule.get("flags", {}).get("T1.1"):
            pre_tags.append("[PRE-DETECTED: T1.1 Loud Failure]")
        if rule.get("flags", {}).get("T1.2"):
            pre_tags.append("[PRE-DETECTED: T1.2 Silent Failure]")
        if rule.get("flags", {}).get("T1.3"):
            pre_tags.append("[PRE-DETECTED: T1.3 Partial Failure]")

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
    session_index: int,
) -> str:
    session_id = "?"
    sessions = artifact_layer.get("sessions", [])
    if not sessions:
        sessions = agents_layer.get("sessions", [])
    if not sessions:
        sessions = tools_layer.get("sessions", [])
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

    # Extract agent memory/system prompt
    agents = agents_layer.get("agent_profiles", {}).values()
    agent_info = ""
    for agent in agents:
        name = agent.get("agent_name", "unknown") if isinstance(agent, dict) else getattr(agent, "agent_name", "unknown")
        prompt = agent.get("system_prompt", "") if isinstance(agent, dict) else getattr(agent, "system_prompt", "")
        memory = agent.get("memory", "") if isinstance(agent, dict) else getattr(agent, "memory", "")
        if prompt or memory:
            agent_info += f"- Agent '{name}':\n"
            if prompt:
                agent_info += f"  System Prompt: {prompt}\n"
            if memory:
                agent_info += f"  Memory: {memory}\n"

    agent_info_str = f"─── AGENT KNOWLEDGE / MEMORY ─────────────────────────────────────────────────\n{agent_info}\n" if agent_info else ""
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
{_get_invocations_text(all_invocations, rule_flags)}

{agent_info_str}─── RULE-BASED PRE-DETECTION SUMMARY (T1.1, T1.2, T1.3) ─────────────────────
{rule_summary}

=== END OF TRACE ===
""".strip()


# ── LLM judge ────────────────────────────────────────────────────────────────

def _build_judge_prompt(
    narrative: str,
) -> str:
    modes_block_lines = []
    for mode_id in _LLM_FAILURE_MODE_IDS:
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
) -> dict[str, Any]:
    cleaned = response.strip()
    cleaned = re.sub(r"<(thought|think)>.*?</\1>", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    if cleaned.startswith("@@"):
        cleaned = cleaned[2:]
    if cleaned.endswith("@@"):
        cleaned = cleaned[:-2]

    summary = "Could not extract summary."
    match = re.search(r"A\.\s*(.*?)(?=B\.|C\.|$)", cleaned, re.IGNORECASE | re.DOTALL)
    if match:
        summary = match.group(1).strip()

    task_completed = False
    task_completed_reason = ""
    b_block_match = re.search(r"B\.(.*?)(?=C\.|$)", cleaned, re.IGNORECASE | re.DOTALL)
    b_block = b_block_match.group(1) if b_block_match else cleaned
    task_match = re.search(r"(yes|no)\b.*?\((.*)\)", b_block, re.IGNORECASE | re.DOTALL)
    if task_match:
        task_completed = task_match.group(1).lower() == "yes"
        task_completed_reason = task_match.group(2).strip()
    else:
        task_match = re.search(r"(yes|no)\b", b_block, re.IGNORECASE)
        if task_match:
            task_completed = task_match.group(1).lower() == "yes"

    failure_modes: dict[str, bool] = {}
    reasons: dict[str, list[str]] = {}

    pre_detected_t1: set[str] = set()
    for data in rule_flags.values():
        for k, v in data.get("flags", {}).items():
            if v:
                pre_detected_t1.add(k)

    # Automatically apply T1.* flags from rule-based detection without LLM intervention
    for mode_id in ["T1.1", "T1.2", "T1.3"]:
        failure_modes[mode_id] = mode_id in pre_detected_t1
        reasons[mode_id] = (["Pre-detected by automated rule"] if failure_modes[mode_id]
                            else ["No rule violation detected"])

    for mode_id in _LLM_FAILURE_MODE_IDS:
        detected = False
        reason_list: list[str] = []
        escaped = re.escape(mode_id)

        # Extract all reason strings (parenthesised clauses) from the mode's block.
        # Capture from the mode ID to the next mode ID (or EOF) to allow multi-line
        # reasons while avoiding bleed into the next failure mode.
        mode_block_match = re.search(rf"{escaped}(.*?)(?=T\d\.\d|$)", cleaned, re.IGNORECASE | re.DOTALL)
        if mode_block_match:
            block = mode_block_match.group(1)

            # Unified instance extractor: matches `instance N:` with or without
            # a bullet prefix, inside any wrapping (parentheses, semicolons, etc.)
            # Handles three judge output styles:
            #  Style A — bullet lines:  - instance N: **Tool** span=id — reason
            #  Style B — semicolons:    (instance 1: ...; instance 2: ...; ...)
            #  Style C — plain lines:     instance N: Tool span=id — reason
            instance_matches = list(re.finditer(
                r"(?:[-\u2022*]\s*)?instance\s*(\d+)[:\s]+(.+?)"
                r"(?=(?:[-\u2022*]\s*)?instance\s*\d+[:\s]"  # before next instance
                r"|\)\s*\Z"                                    # before closing paren at end
                r"|;\s*\n"                                    # before semicolon+newline
                r"|\n\n|\Z)",                                 # double newline or EOF
                block, re.IGNORECASE | re.DOTALL
            ))
            for rm in instance_matches:
                num = rm.group(1)
                clause = re.sub(r"\*{1,2}", "", rm.group(2)).strip().rstrip(";,. ")
                if clause:
                    reason_list.append(f"instance {len(reason_list)+1}: {clause}")

            # Priority 2 (fallback): parenthesised clauses — only when no
            # instance lines found AND only accept clauses that look like
            # genuine failure reasons (must reference a span ID or contain
            # an em-dash explanation).  This prevents the judge's "no"
            # justifications (which contain tool name lists in parens) from
            # being captured as reasons.
            if not reason_list:
                for rm in re.finditer(r"\(([^()]+)\)", block, re.DOTALL):
                    clause = rm.group(1).strip()
                    if (len(clause) > 30
                            and ("span=" in clause
                                 or " — " in clause
                                 or " -- " in clause)):
                        reason_list.append(clause)

        override_match = re.search(
            rf"{escaped}[^\n]*override[^\n]*?(yes|no)\b",
            cleaned,
            re.IGNORECASE,
        )
        if override_match:
            detected = override_match.group(1).lower() == "yes"
        else:
            for pattern in [
                rf"{escaped}\s*[:\-]?\s*(yes|no)",
                rf"C\.?\s*{escaped}\s*(yes|no)",
                rf"{escaped}[^\n]*?(yes|no)\b",
            ]:
                m = re.search(pattern, cleaned, re.IGNORECASE)
                if m:
                    detected = m.group(1).lower() == "yes"
                    break
            else:
                detected = False

        # --- Enforce non-empty reason list ---
        # IMPORTANT: if the mode was NOT detected, discard any reasons collected
        # above (they came from the judge's "no" justification, not from instance
        # lines) and replace with the standard not-present message.
        if not detected:
            reason_list = [f"{mode_id} not present in this trace"]
        elif not reason_list:
            reason_list = [f"{mode_id} confirmed as present by LLM judge (no explicit reason provided)"]

        failure_modes[mode_id] = detected
        reasons[mode_id] = reason_list

    return {
        "failure_modes": failure_modes,
        "reasons": reasons,
        "summary": summary,
        "task_completed": task_completed,
        "task_completed_reason": task_completed_reason,
        "raw_response": response,
    }


def _extract_raw_text(response: Any) -> str:
    """Extract the assistant text from any API response shape.

    Some non-standard OpenAI-compatible endpoints (e.g. AgentRouter) may
    return a plain string, a dict, or an object that lacks .choices.
    This helper tries every known layout before falling back to str().
    """
    # Standard OpenAI SDK ChatCompletion object
    if hasattr(response, "choices") and response.choices:
        msg = response.choices[0].message
        return (msg.content or "") if hasattr(msg, "content") else str(msg)

    # Raw string returned directly
    if isinstance(response, str):
        return response

    # Dict-shaped response (some proxies return the raw JSON as a dict)
    if isinstance(response, dict):
        # {"content": "..."} or {"text": "..."} or {"message": {"content": "..."}}
        if "content" in response:
            return str(response["content"])
        if "text" in response:
            return str(response["text"])
        msg = response.get("message", {})
        if isinstance(msg, dict) and "content" in msg:
            return str(msg["content"])
        choices = response.get("choices", [])
        if choices:
            first = choices[0]
            if isinstance(first, dict):
                return str(first.get("message", {}).get("content", ""))

    # Last resort
    return str(response)


def _call_judge(
    narrative: str,
    rule_flags: dict,
    config: TFTConfig,
) -> dict[str, Any]:
    """Run the TFT judge prompt through the shared MASEF judge LLM.

    When ``config`` carries any legacy CLI override
    (:attr:`TFTConfig.judge_model` / ``judge_api_key`` / ``judge_base_url``)
    we build a one-off OpenAI client so the standalone CLI keeps working.
    Otherwise the call is routed through
    :meth:`core.registry.MASEFRegistry.judge` with ``role="tft"``.
    """
    prompt = _build_judge_prompt(narrative)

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

    return _parse_judge_response(raw_text, rule_flags)



# ── Risk summary ──────────────────────────────────────────────────────────────

_RISK_WEIGHTS = {
    "T1.1": 1,
    "T1.2": 2,
    "T1.3": 1,
    "T2.1": 3,
    "T2.2": 2,
}

_RISK_THRESHOLDS = {"low": 2, "medium": 4, "high": 6}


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

    has_critical_path = "T1.2" in detected_failures and "T2.1" in detected_failures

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
    if not sessions:
        sessions = agents_layer.get("sessions", [])
    if not sessions:
        sessions = tools_layer.get("sessions", [])

    if not (0 <= config.session_index < len(sessions)):
        return {"error": f"session_index {config.session_index} out of range"}

    session = sessions[config.session_index]
    session_id = session.get("session_id", "?")
    task_query = session.get("input_query", session.get("task", "unknown task"))

    all_invocations = _extract_invocations(tools_layer)

    # Step 1: rule-based (T1.x)
    rule_flags = _rule_based_detection(all_invocations, config.partial_length_threshold)

    # Step 2: LLM judge (T2.1, T2.2 — and confirmation of rule-detected T1.x)
    narrative = _build_narrative(
        tools_layer, agents_layer, artifact_layer,
        task_query, rule_flags,
        config.session_index,
    )

    if config.skip_llm:
        failure_modes: dict[str, bool] = {m: False for m in _FAILURE_MODE_IDS}
        reasons: dict[str, list[str]] = {}
        for data in rule_flags.values():
            for k, v in data.get("flags", {}).items():
                if v:
                    failure_modes[k] = True
        for mode_id in _FAILURE_MODE_IDS:
            if failure_modes[mode_id]:
                reasons[mode_id] = ["Pre-detected by automated rule (skip_llm=True)"]
            else:
                reasons[mode_id] = [f"{mode_id} not present in this trace (skip_llm=True)"]
        raw = {
            "failure_modes": failure_modes,
            "reasons": reasons,
            "summary": "LLM judge skipped (skip_llm=True). Rule-based results only.",
            "task_completed": None,
            "raw_response": None,
        }
    else:
        raw = _call_judge(narrative, rule_flags, config)

    detected_failures: dict[str, dict] = {}
    for mode_id, detected in raw.get("failure_modes", {}).items():
        if detected:
            meta = TOOLS_TAXONOMY.get(mode_id, {})
            category = meta.get("category", "?")
            _raw_reasons: list = raw.get("reasons", {}).get(mode_id, [])
            if isinstance(_raw_reasons, str):
                _raw_reasons = [_raw_reasons]
            detected_failures[mode_id] = {
                "name": meta.get("name", "?"),
                "category": TOOL_CATEGORIES.get(category, {}).get("name", category),
                "detection_method": meta.get("detection", "?"),
                "stage": meta.get("stage_span", "?"),
                "description": meta.get("description", "?"),
                "risk": meta.get("risk", "?"),
                # All documented instances of the failure in this session
                "reasons": _raw_reasons,
                # Backward-compat single string (first reason)
                "reason": _raw_reasons[0] if _raw_reasons else "",
            }

    # T2.1, T2.2 are LLM session-level verdicts with no reliable per-span attribution.
    # T1.x rule flags are attributed per span.
    llm_confirmed: set[str] = {
        mode_id
        for mode_id, detected in raw.get("failure_modes", {}).items()
        if detected
    }

    invocation_summary: list[dict] = []
    for inv in all_invocations:
        span = inv.get("span_id", inv.get("invocation_id", "?"))
        inv_failures: list[str] = []

        # Rule-based pre-detections (T1.x) — per span, precise attribution
        rule = rule_flags.get(span, {})
        for k, v in rule.get("flags", {}).items():
            if v and k in llm_confirmed:
                inv_failures.append(k)

        inv_failures.sort()

        invocation_summary.append({
            "span_id": span,
            "tool_name": inv.get("tool_name", "?"),
            "calling_agent": inv.get("calling_agent", "?"),
            "status": inv.get("status", "?"),
            "duration_ms": inv.get("duration_ms", 0),
            "detected_failures": inv_failures,
        })

    return {
        "session_id": session_id,
        "task": task_query,
        "task_completed": raw.get("task_completed"),
        "task_completed_reason": raw.get("task_completed_reason", ""),
        "summary": raw.get("summary"),
        "invocation_summary": invocation_summary,
        "detected_failures": detected_failures,
        "total_detected": len(detected_failures),
        "risk_summary": _compute_risk_summary(detected_failures),
        "rule_pre_detection": rule_flags,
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
    from layers.artifact.processing.parser import ArtifactLayerParser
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
    if skip_llm:
        config_kwargs.setdefault("judge_api_key", "dummy")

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
        skip_llm=args.skip_llm,
    )
    if args.json:
        print(json.dumps(result["result"], indent=2))


if __name__ == "__main__":
    main()
