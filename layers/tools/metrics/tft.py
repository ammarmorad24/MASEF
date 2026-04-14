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
from typing import Any, Optional

from openai import OpenAI

if __package__ in (None, ""):
    ROOT = Path(__file__).resolve().parent.parent.parent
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
    text = str(result).strip()
    if len(text) < threshold:
        return True
    if text.endswith("...") or text.endswith("…"):
        return True
    truncation_patterns = [
        r"\.\.\.$",
        r"\[truncated\]",
        r"\[cut off\]",
        r"\.{3}\s*$",
    ]
    for pat in truncation_patterns:
        if re.search(pat, text, re.IGNORECASE):
            return True
    return False


def _rule_based_detection(
    invocations: list[dict],
    threshold: int,
) -> dict[str, dict[str, Any]]:
    """Returns per-invocation rule-based flags for T1.1, T1.2, T1.3."""
    results: dict[str, dict[str, Any]] = {}

    for inv in invocations:
        span = inv.get("span_id", inv.get("invocation_id", "?"))
        status = (inv.get("status") or "").lower()
        result = inv.get("result")
        tool_name = inv.get("tool_name", "?")

        flags: dict[str, bool] = {
            "T1.1": status == "error",
            "T1.2": status == "success" and _is_empty_result(result),
            "T1.3": (
                status == "success"
                and not _is_empty_result(result)
                and _is_partial_result(result, threshold)
            ),
        }

        if any(flags.values()):
            results[span] = {
                "tool_name": tool_name,
                "status": status,
                "flags": flags,
            }

    return results


# ── Embedding-based pre-detection (T2.1) ─────────────────────────────────────

def _load_sentence_model(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(model_name)
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers is required for T2.1 (semantic failure) detection. "
            "Install it with: pip install sentence-transformers"
        ) from exc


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
    model_name: str,
    threshold: float,
) -> dict[str, dict[str, Any]]:
    """Runs cosine similarity between each result and the task query.

    Low similarity → candidate T2.1 (semantic failure).
    Only runs on invocations with non-empty successful results.
    """
    candidates = [
        inv for inv in invocations
        if (inv.get("status") or "").lower() == "success"
        and not _is_empty_result(inv.get("result"))
    ]
    if not candidates:
        return {}

    model = _load_sentence_model(model_name)

    texts = [task_query] + [str(inv.get("result", ""))[:1000] for inv in candidates]
    embeddings = model.encode(texts, convert_to_numpy=True)

    query_vec = embeddings[0]
    results: dict[str, dict[str, Any]] = {}

    for i, inv in enumerate(candidates):
        span = inv.get("span_id", inv.get("invocation_id", "?"))
        result_vec = embeddings[i + 1]
        sim = _cosine_similarity(query_vec, result_vec)
        if sim < threshold:
            results[span] = {
                "tool_name": inv.get("tool_name", "?"),
                "semantic_similarity": round(sim, 4),
                "threshold": threshold,
                "T2.1": True,
            }

    return results


# ── Narrative builder ─────────────────────────────────────────────────────────

def _get_tool_inventory_text(tools_layer: dict) -> str:
    lines = []
    for name, profile in tools_layer.get("tool_profiles", {}).items():
        status = "invoked" if profile.get("invoked") else "NEVER invoked"
        bound = profile.get("bound_to_agents", [])
        desc = (profile.get("description") or "")[:200].replace("\n", " ")
        params = json.dumps(
            profile.get("parameters", {}).get("properties", {})
        )[:200]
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
        dur = inv.get("duration_ms", 0)
        result = str(inv.get("result", ""))[:400]

        pre_tags: list[str] = []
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
            f"    Result    : {result}..."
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
            f"similarity={data.get('semantic_similarity', '?')}"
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
    match = re.search(r"A\.\s*(.*?)(?=B\.|$)", cleaned, re.IGNORECASE | re.DOTALL)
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
    client = OpenAI(api_key=config.api_key, base_url=config.base_url)
    prompt = _build_judge_prompt(narrative, rule_flags, embedding_flags)
    response = client.chat.completions.create(
        model=config.model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    raw_text = response.choices[0].message.content if response.choices else ""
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
    if score <= _RISK_THRESHOLDS["low"]:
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
                config.embedding_model,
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

    invocation_summary: list[dict] = []
    for inv in all_invocations:
        span = inv.get("span_id", inv.get("invocation_id", "?"))
        inv_failures: list[str] = []

        rule = rule_flags.get(span, {})
        for k, v in rule.get("flags", {}).items():
            if v:
                inv_failures.append(k)

        emb = embedding_flags.get(span, {})
        if emb.get("T2.1"):
            inv_failures.append("T2.1")

        invocation_summary.append({
            "span_id": span,
            "tool_name": inv.get("tool_name", "?"),
            "calling_agent": inv.get("calling_agent", "?"),
            "status": inv.get("status", "?"),
            "duration_ms": inv.get("duration_ms", 0),
            "detected_failures": inv_failures,
            "semantic_similarity": embedding_flags.get(span, {}).get(
                "semantic_similarity", None
            ),
        })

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
        "embedding_pre_detection": embedding_flags,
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
    if api_key is not None:
        config_kwargs["api_key"] = api_key
    if model is not None:
        config_kwargs["model"] = model
    if base_url is not None:
        config_kwargs["base_url"] = base_url
    if embedding_model is not None:
        config_kwargs["embedding_model"] = embedding_model
    if semantic_threshold is not None:
        config_kwargs["semantic_threshold"] = semantic_threshold
    if skip_llm:
        config_kwargs.setdefault("api_key", "dummy")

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
