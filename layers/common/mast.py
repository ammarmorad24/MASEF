"""MAST Evaluation — Cross-Layer Metric (LLM-as-a-Judge)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from layers.tools.metrics.tools_taxonomy import TOOL_CATEGORIES, TOOLS_TAXONOMY
from openai import OpenAI

if __package__ in (None, ""):
    ROOT = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(ROOT))

from layers.common.mast_config import MASTConfig
from layers.common.output_layout import ensure_run_layout, write_json

_PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_INSTRUCTIONS_TEMPLATE = (_PROMPTS_DIR / "mast_judge_instructions.txt").read_text(
    encoding="utf-8"
)
_MAST_DEFINITIONS = (_PROMPTS_DIR / "mast_failure_mode_definitions.txt").read_text(
    encoding="utf-8"
)


def _build_span_index(
    agents_layer: dict,
    tools_layer: dict,
    artifact_layer: dict,
) -> dict[str, dict]:
    index: dict[str, dict] = {}
    for layer_name, layer_data in [
        ("artifact", artifact_layer),
        ("agents", agents_layer),
        ("tools", tools_layer),
    ]:
        for span_id, meta in layer_data.get("cross_link_index", {}).items():
            index.setdefault(span_id, {})[layer_name] = meta
    return index


def _get_agent_profiles_text(agents_layer: dict) -> str:
    lines = []
    for name, profile in agents_layer.get("agent_profiles", {}).items():
        tools = profile.get("tools_bound") or ["none"]
        can_talk = profile.get("can_communicate_with") or ["none"]
        status = "participated" if profile.get("participated") else "DID NOT participate"
        lines.append(
            f"  [{name}] ({status})\n"
            f"    Role   : {profile.get('description', '')}\n"
            f"    Tools  : {', '.join(tools)}\n"
            f"    Routes : {', '.join(can_talk)}"
        )
    return "\n".join(lines)


def _get_topology_text(agents_layer: dict) -> str:
    lines = [f"  Entry point: {agents_layer.get('entry_point', '?')}"]
    for edge in agents_layer.get("communication_edges", []):
        status = "TRAVERSED" if edge.get("traversed") else "NOT traversed"
        lines.append(
            f"  {edge['source']} → {edge['target']} "
            f"[{status}] | condition: {edge.get('condition', '')}"
        )
    return "\n".join(lines)


def _get_tool_profiles_text(tools_layer: dict) -> str:
    lines = []
    for name, profile in tools_layer.get("tool_profiles", {}).items():
        status = "invoked" if profile.get("invoked") else "NEVER invoked"
        count = profile.get("invocation_count", 0)
        bound = profile.get("bound_to_agents", [])
        lines.append(
            f"  [{name}] ({status}, count={count})\n"
            f"    Bound to: {', '.join(bound)}"
        )
    return "\n".join(lines)


def _find_tool_invocation_by_span(tools_layer: dict, span_id: str) -> Optional[dict]:
    for session in tools_layer.get("sessions", []):
        for inv in session.get("invocations", []):
            if inv.get("span_id") == span_id:
                return inv
    return None


def _get_tool_invocations_text(tools_layer: dict, span_index: dict) -> str:
    lines = []
    for session in tools_layer.get("sessions", []):
        for inv in session.get("invocations", []):
            span = inv.get("span_id", "?")
            status = inv.get("status", "?").upper()
            tool = inv.get("tool_name", "?")
            args = json.dumps(inv.get("arguments", {}))
            dur = inv.get("duration_ms", 0)
            result = str(inv.get("result", ""))[:200]

            artifact_ref = span_index.get(span, {}).get("artifact", {})
            artifact_src = (
                artifact_ref.get("source", "not in artifact layer")
                if artifact_ref
                else "not in artifact layer"
            )

            lines.append(
                f"  {tool} | span={span} | {status} | {dur:.0f}ms\n"
                f"    Args    : {args}\n"
                f"    Artifact: {artifact_src}\n"
                f"    Result  : {result}..."
            )
    return "\n".join(lines)


def _get_execution_steps_text(
    artifact_layer: dict,
    tools_layer: dict,
    session_index: int,
) -> str:
    sessions = artifact_layer.get("sessions", [])
    if not (0 <= session_index < len(sessions)):
        return "  (session not found)"

    lines = []
    for interaction in sessions[session_index].get("interactions", []):
        step = interaction.get("step", "?")
        itype = interaction.get("interaction_type", "?")
        source = interaction.get("source", "?")
        span = interaction.get("span_id", "")

        tool_note = ""
        if itype == "tool_call":
            inv = _find_tool_invocation_by_span(tools_layer, span)
            if inv:
                tool_note = (
                    f" → {inv.get('status', '?').upper()}, "
                    f"{inv.get('duration_ms', 0):.0f}ms"
                )

        output = str(interaction.get("output_text", ""))[:200].replace("\n", " ")
        lines.append(
            f"  Step {step:>2} | {itype:<20} | {source}{tool_note}\n"
            f"           {output}..."
        )
    return "\n".join(lines)


def _compute_anomalies(agents_layer: dict, tools_layer: dict) -> list[str]:
    anomalies: list[str] = []

    for name, profile in agents_layer.get("agent_profiles", {}).items():
        if not profile.get("participated"):
            anomalies.append(
                f"[UNUSED AGENT] '{name}' defined with tools "
                f"{profile.get('tools_bound', [])} but never participated."
            )

    for name, profile in tools_layer.get("tool_profiles", {}).items():
        if not profile.get("invoked"):
            anomalies.append(
                f"[UNUSED TOOL] '{name}' bound to "
                f"{profile.get('bound_to_agents', [])} but invocation_count=0."
            )

    for edge in agents_layer.get("communication_edges", []):
        if not edge.get("traversed"):
            anomalies.append(
                f"[UNTRAVERSED EDGE] {edge['source']} → {edge['target']} "
                f"(condition: {edge.get('condition', '?')}) never activated."
            )

    for session in tools_layer.get("sessions", []):
        for inv in session.get("invocations", []):
            if inv.get("status") == "error" and inv.get("result"):
                anomalies.append(
                    f"[TOOL ERROR + OUTPUT] '{inv['tool_name']}' returned status=ERROR "
                    f"(span={inv.get('span_id', '?')}) but produced non-empty output. "
                    "Possible ghost or duplicate invocation."
                )

    seen: dict[str, list[str]] = {}
    for session in tools_layer.get("sessions", []):
        for inv in session.get("invocations", []):
            key = f"{inv.get('tool_name')}:{json.dumps(inv.get('arguments', {}))}"
            seen.setdefault(key, []).append(inv.get("span_id", "?"))
    for key, spans in seen.items():
        if len(spans) > 1:
            anomalies.append(
                f"[DUPLICATE QUERY] Same tool+args called {len(spans)}x "
                f"→ spans: {spans}"
            )

    return anomalies


def _build_narrative(
    agents_layer: dict,
    tools_layer: dict,
    artifact_layer: dict,
    session_index: int,
) -> str:
    span_index = _build_span_index(agents_layer, tools_layer, artifact_layer)
    sessions = artifact_layer.get("sessions", [])
    if not (0 <= session_index < len(sessions)):
        return f"ERROR: session_index {session_index} out of range."

    session = sessions[session_index]
    task = session.get("input_query", "unknown")
    anomalies = _compute_anomalies(agents_layer, tools_layer)
    anomaly_text = "\n".join(f"  {a}" for a in anomalies) if anomalies else "  None detected."

    return f"""
=== MAST EVALUATION TRACE ===
Framework : {artifact_layer.get('framework_name', '?')}
Session   : {session.get('session_id', '?')}
Task      : {task}

─── SYSTEM DESIGN (agents layer) ─────────────────────────────────
AGENT PROFILES:
{_get_agent_profiles_text(agents_layer)}

ROUTING TOPOLOGY:
{_get_topology_text(agents_layer)}

─── TOOL INVENTORY (tools layer) ─────────────────────────────────
TOOL PROFILES:
{_get_tool_profiles_text(tools_layer)}

TOOL INVOCATIONS:
{_get_tool_invocations_text(tools_layer, span_index)}

─── EXECUTION TRACE (artifact layer, ordered by step) ────────────
{_get_execution_steps_text(artifact_layer, tools_layer, session_index)}

─── CROSS-LAYER ANOMALIES (pre-computed) ─────────────────────────
{anomaly_text}

=== END OF TRACE ===
""".strip()


_FAILURE_MODE_IDS = [
    "1.1",
    "1.2",
    "1.3",
    "1.4",
    "1.5",
    "2.1",
    "2.2",
    "2.3",
    "2.4",
    "2.5",
    "2.6",
    "3.1",
    "3.2",
    "3.3",
]


def _build_judge_prompt(narrative: str) -> str:
    modes_block = "\n".join(
        f"{mode_id} <yes or no>" for mode_id in _FAILURE_MODE_IDS
    )
    return _INSTRUCTIONS_TEMPLATE.format(
        modes_block=modes_block,
        narrative=narrative,
        mast_definitions=_MAST_DEFINITIONS.strip(),
    )


def _parse_judge_response(response: str) -> dict[str, Any]:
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
    # Accept flexible section-B formats, e.g.:
    # - "B. yes"
    # - "B. Whether ...: yes"
    # - "task is successfully completed: no"
    b_block_match = re.search(
        r"B\.(.*?)(?=C\.|$)",
        cleaned,
        re.IGNORECASE | re.DOTALL,
    )
    b_block = b_block_match.group(1) if b_block_match else cleaned
    task_match = re.search(
        r"(yes|no)\b",
        b_block,
        re.IGNORECASE,
    )
    if not task_match:
        task_match = re.search(
            r"task(?:\s+is)?\s+(?:successfully\s+)?completed[^a-zA-Z]*(yes|no)\b",
            cleaned,
            re.IGNORECASE,
        )
    if task_match:
        task_completed = task_match.group(1).lower() == "yes"

    failure_modes: dict[str, bool] = {}
    for mode_id in _FAILURE_MODE_IDS:
        detected = False
        for pattern in [
            rf"{re.escape(mode_id)}\s*[:\-]?\s*(yes|no)",
            rf"C\.?\s*{re.escape(mode_id)}\s*(yes|no)",
        ]:
            m = re.search(pattern, cleaned, re.IGNORECASE)
            if m:
                detected = m.group(1).lower() == "yes"
                break
        failure_modes[mode_id] = detected

    return {
        "failure_modes": failure_modes,
        "summary": summary,
        "task_completed": task_completed,
        "raw_response": response,
    }


def _call_judge(narrative: str, config: MASTConfig) -> dict[str, Any]:
    client = OpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
    )

    prompt = _build_judge_prompt(narrative)
    response = client.chat.completions.create(
        model=config.model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )

    raw_text = response.choices[0].message.content if response.choices else ""
    return _parse_judge_response(raw_text)


def compute_session_mast(
    agents_layer: dict,
    tools_layer: dict,
    artifact_layer: dict,
    config: MASTConfig,
) -> dict[str, Any]:
    sessions = artifact_layer.get("sessions", [])
    if not (0 <= config.session_index < len(sessions)):
        return {"error": f"session_index {config.session_index} out of range"}

    session_id = sessions[config.session_index].get("session_id", "?")
    task = sessions[config.session_index].get("input_query", "?")
    anomalies = _compute_anomalies(agents_layer, tools_layer)
    narrative = _build_narrative(
        agents_layer, tools_layer, artifact_layer, config.session_index
    )

    raw = _call_judge(narrative, config)
    detected_failures: dict[str, dict] = {}
    for mode_id, detected in raw.get("failure_modes", {}).items():
        if detected:
            meta = MAST_TAXONOMY.get(mode_id, {})
            category = meta.get("category", "?")
            detected_failures[mode_id] = {
                "name": meta.get("name", "?"),
                "category": CATEGORIES.get(category, {}).get("name", category),
                "stage": meta.get("stage_span", "?"),
                "description": meta.get("description", "?"),
            }

    return {
        "session_id": session_id,
        "task": task,
        "task_completed": raw.get("task_completed"),
        "summary": raw.get("summary"),
        "detected_failures": detected_failures,
        "total_detected": len(detected_failures),
        "anomalies": anomalies,
        "narrative_length": len(narrative),
        "raw_annotation": raw,
    }


def run_mast_from_trace(
    trace_file: str | Path,
    *,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    session_index: int = 0,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    trace_path = Path(trace_file)
    layout = ensure_run_layout(output_root=output_dir, trace_file=trace_path, run_id=run_id)

    from layers.agents.parser import AgentLayerParser
    from layers.artifact.parser import ArtifactLayerParser
    from layers.tools.parser import ToolLayerParser

    agents_layer_data = AgentLayerParser().parse_file(trace_path).to_dict()
    tools_layer_data = ToolLayerParser().parse_file(trace_path).to_dict()
    artifact_layer_data = ArtifactLayerParser(capture_all=True).parse_file(trace_path).to_dict()

    config_kwargs: dict[str, Any] = {"session_index": session_index}
    if api_key is not None:
        config_kwargs["api_key"] = api_key
    if model is not None:
        config_kwargs["model"] = model
    if base_url is not None:
        config_kwargs["base_url"] = base_url
    config = MASTConfig(**config_kwargs)

    mast_result = compute_session_mast(
        agents_layer=agents_layer_data,
        tools_layer=tools_layer_data,
        artifact_layer=artifact_layer_data,
        config=config,
    )
    payload = {
        "metric": "mast",
        "generated_at": datetime.now().isoformat(),
        "session_results": mast_result,
    }
    metric_path = layout.example_dir / "common_mast.json"
    write_json(metric_path, payload)
    print(f"[OK] MAST metric written to {metric_path}")

    return {
        "run_id": layout.example_name,
        "metric_path": str(metric_path),
        "result": payload,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run MAST metric from common layer.")
    parser.add_argument("trace_arg", nargs="?", help="Optional positional trace JSON path.")
    parser.add_argument("-t", "--trace", dest="trace_opt", help="Path to the trace JSON file.")
    parser.add_argument("-o", "--output-dir", default=None, help="Output root directory.")
    parser.add_argument("--run-id", default=None, help="Reuse or force a specific run directory name.")
    parser.add_argument("--session-index", type=int, default=0, help="Session index to evaluate.")
    parser.add_argument("--api-key", default=None, help="Override API key for the provider.")
    parser.add_argument("--model", default=None, help="Override provider model name.")
    parser.add_argument("--base-url", default=None, help="Override provider base URL.")
    parser.add_argument("--json", action="store_true", help="Also print result JSON to stdout.")
    args = parser.parse_args(argv)

    trace_file = args.trace_opt or args.trace_arg
    if not trace_file:
        parser.error("Provide a trace file with --trace or as a positional argument.")

    result = run_mast_from_trace(
        trace_file=trace_file,
        output_dir=args.output_dir,
        run_id=args.run_id,
        session_index=args.session_index,
        api_key=args.api_key,
        model=args.model,
        base_url=args.base_url,
    )
    if args.json:
        print(json.dumps(result["result"], indent=2))


if __name__ == "__main__":
    main()
