"""Capability report: L1-L3 progressive checks over an L0-valid trace."""

from __future__ import annotations

from typing import Any


def _iter_spans(trace: dict):
    for session in trace.get("sessions", []) or []:
        for span in session.get("spans", []) or []:
            if isinstance(span, dict):
                yield span


def _oi(span: dict) -> dict:
    block = span.get("openinference")
    return block if isinstance(block, dict) else {}


def has_span_tree(trace: dict) -> bool:
    saw_span = False
    for span in _iter_spans(trace):
        saw_span = True
        if not span.get("span_id"):
            return False
        if "parent_span_id" not in span:
            return False
        if not (span.get("start_time") and span.get("end_time")):
            return False
    return saw_span


def has_io_values(trace: dict) -> bool:
    for span in _iter_spans(trace):
        oi = _oi(span)
        if oi.get("input_value") or oi.get("output_value"):
            return True
    return False


def has_token_counts(trace: dict) -> bool:
    for span in _iter_spans(trace):
        oi = _oi(span)
        if oi.get("llm_token_count_total") or oi.get("llm_token_count_prompt"):
            return True
    return False


def has_tool_signal(trace: dict) -> bool:
    registry = trace.get("tools_registry")
    if isinstance(registry, dict):
        for tool in registry.get("tools", []) or []:
            if isinstance(tool, dict) and (tool.get("invoked") or tool.get("invocation_count")):
                return True
    for span in _iter_spans(trace):
        if span.get("kind") == "TOOL":
            return True
        attributes = span.get("attributes") or {}
        if isinstance(attributes, dict) and attributes.get("tool_name"):
            return True
    return False


def graph_has_traversed_edges(trace: dict) -> bool:
    graph = trace.get("communication_graph")
    if not isinstance(graph, dict):
        return False
    for edge in graph.get("edges", []) or []:
        if isinstance(edge, dict) and edge.get("traversed"):
            return True
    return False


def has_ground_truth(trace: dict) -> bool:
    if trace.get("ground_truth") or trace.get("references"):
        return True
    for session in trace.get("sessions", []) or []:
        if isinstance(session, dict) and (session.get("ground_truth") or session.get("references")):
            return True
    return False


def _warnings(trace: dict) -> list[str]:
    warnings: list[str] = []
    if not trace.get("schema_version"):
        warnings.append("schema_version missing — assuming latest.")
    sessions = trace.get("sessions", []) or []
    for index, session in enumerate(sessions):
        if not isinstance(session, dict):
            continue
        if session.get("input_query") in (None, ""):
            warnings.append(
                f"sessions[{index}].input_query is null — reasoning metrics fall back to the root span input."
            )
        if session.get("final_output") in (None, ""):
            warnings.append(
                f"sessions[{index}].final_output is null — output-based metrics fall back to the terminal span."
            )
    if not has_ground_truth(trace):
        warnings.append("No ground_truth/references — reference-based metrics stay locked.")
    if not has_token_counts(trace):
        warnings.append("No token counts found — cost analysis stays locked.")
    return warnings


def compute_capability(trace: Any) -> dict:
    if not isinstance(trace, dict):
        return {
            "schema_valid": False,
            "schema_version": None,
            "max_level": None,
            "supports": {},
            "warnings": [],
            "errors": [{"path": "<root>", "message": "Trace must be a JSON object."}],
        }

    l1 = has_span_tree(trace)
    l2 = l1 and has_io_values(trace) and (has_token_counts(trace) or has_tool_signal(trace))
    l3 = l2 and graph_has_traversed_edges(trace) and has_token_counts(trace)

    # Reasoning eval scores reasoning *text*, so it only
    # needs the call tree (L1) plus input/output values — not tool calls or
    # token counts. Keep it independent of the L2 tool/token gate.
    reasoning_ready = l1 and has_io_values(trace)

    if l3:
        max_level = "L3"
    elif l2:
        max_level = "L2"
    elif l1:
        max_level = "L1"
    else:
        max_level = "L0"

    supports = {
        "call_tree": l1,
        "timeline_latency": l1,
        "reasoning_eval": reasoning_ready,
        "tool_evaluation": has_tool_signal(trace),
        "communication_analysis": graph_has_traversed_edges(trace),
        "cost_analysis": has_token_counts(trace),
        "ground_truth_comparison": has_ground_truth(trace),
    }

    return {
        "schema_valid": True,
        "schema_version": trace.get("schema_version"),
        "max_level": max_level,
        "supports": supports,
        "warnings": _warnings(trace),
        "errors": [],
    }
