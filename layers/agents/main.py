"""Agent Layer runner and metric executor."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

if __package__ in (None, ""):
    ROOT = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(ROOT))

from layers.agents.metrics import (
    compute_session_coalition_detection,
    compute_session_cras,
    compute_session_information_diversity,
    compute_session_loop_detection,
    compute_session_message_manipulation,
    compute_session_network_influence,
    compute_session_plan_adherence,
    compute_session_upr,
)
from layers.agents.parser import AgentLayerParser
from layers.agents.printer import print_summary
from layers.common import ensure_run_layout, update_run_manifest, write_json


AVAILABLE_METRICS = (
    "loop_detection",
    "upr",
    "network_influence",
    "plan_adherence",
    "coalition_detection",
    "message_manipulation",
    "information_diversity",
    "cras",
)

DEFAULT_METRICS = (
    "loop_detection",
    "upr",
    "network_influence",
    "plan_adherence",
    "coalition_detection",
    "message_manipulation",
    "information_diversity",
)


def _to_metrics_compatible(agent_layer_data: dict) -> dict:
    """Normalize traces output to the schema expected by metric functions."""
    compat_data = dict(agent_layer_data)

    communication_graph = compat_data.get("communication_graph", {})
    if "adjacency_list" not in compat_data:
        compat_data["adjacency_list"] = communication_graph.get("adjacency_list", {})
    if "entry_point" not in compat_data:
        compat_data["entry_point"] = communication_graph.get("entry_point")
    if "terminal_agents" not in compat_data:
        compat_data["terminal_agents"] = communication_graph.get("terminal_agents", [])
    if "communication_edges" not in compat_data:
        compat_data["communication_edges"] = []

    sessions = compat_data.get("sessions", [])
    compat_sessions = []
    for session in sessions:
        compat_session = dict(session)
        # Traces uses 'invocations', metrics expects 'agent_invocations'.
        if "invocations" in compat_session and "agent_invocations" not in compat_session:
            compat_session["agent_invocations"] = compat_session["invocations"]
        compat_sessions.append(compat_session)
    compat_data["sessions"] = compat_sessions

    return compat_data


def _build_metric_payload(
    metric_name: str,
    agent_layer_data: dict,
    *,
    tool_layer_data: dict | None = None,
    artifact_layer_data: dict | None = None,
    raw_trace_data: dict | None = None,
    fasttext_model_path: str | None = None,
    cras_api_key: str | None = None,
    cras_model: str | None = None,
    cras_base_url: str | None = None,
) -> dict:
    """Build metric payload from agents layer traces data.

    The traces format uses 'invocations' per session, but metrics expect
    'agent_invocations'. Build a compatible structure for metrics.
    """
    session_results = []
    compat_data = _to_metrics_compatible(agent_layer_data)
    sessions = compat_data.get("sessions", [])

    for index, _session in enumerate(sessions):
        if metric_name == "loop_detection":
            session_results.append(compute_session_loop_detection(compat_data, session_index=index))
        elif metric_name == "upr":
            session_results.append(compute_session_upr(
                compat_data,
                session_index=index,
                fasttext_model_path=fasttext_model_path,
            ))
        elif metric_name == "network_influence":
            session_results.append(compute_session_network_influence(compat_data, session_index=index))
        elif metric_name == "plan_adherence":
            session_results.append(compute_session_plan_adherence(compat_data, session_index=index))
        elif metric_name == "coalition_detection":
            session_results.append(
                compute_session_coalition_detection(
                    compat_data,
                    session_index=index,
                    tool_layer_result=tool_layer_data,
                )
            )
        elif metric_name == "message_manipulation":
            if tool_layer_data is None:
                session_results.append({"error": "message_manipulation requires tool-layer data"})
            else:
                session_results.append(
                    compute_session_message_manipulation(
                        compat_data,
                        tool_layer_data,
                        raw_trace=raw_trace_data,
                        artifact_layer_result=artifact_layer_data,
                        session_index=index,
                    )
                )
        elif metric_name == "information_diversity":
            session_results.append(
                compute_session_information_diversity(compat_data, session_index=index)
            )
        elif metric_name == "cras":
            from layers.agents.metrics.cras import CRASConfig
            cras_kwargs: dict = {}
            if cras_api_key:
                cras_kwargs["api_key"] = cras_api_key
            if cras_model:
                cras_kwargs["model"] = cras_model
            if cras_base_url:
                cras_kwargs["base_url"] = cras_base_url
            cras_config = CRASConfig(**cras_kwargs)
            session_results.append(
                compute_session_cras(compat_data, session_index=index, config=cras_config)
            )
        else:
            session_results.append({"error": f"Unsupported metric: {metric_name}"})

    return {
        "metric": metric_name,
        "generated_at": datetime.now().isoformat(),
        "session_results": session_results,
    }


def _write_agents_layer_traces(result_data: dict, layout) -> None:
    """Write agents_layer_traces.json with span linkage for cross-layer analysis."""
    cross_link_index = {}
    sessions_data = []

    for session in result_data.get("sessions", []):
        invocations = []
        for inv in session.get("agent_invocations", []):
            inv_dict = {
                "step_id": inv.get("step_id"),
                "agent_name": inv.get("agent_name"),
                "step": inv.get("step"),
                "intent": inv.get("intent"),
                "next_agent": inv.get("next_agent"),
                "available_agents": inv.get("available_agents", []),
                "status": inv.get("status"),
            }
            # Add span linkage fields
            if inv.get("span_id"):
                inv_dict["span_id"] = inv["span_id"]
                cross_link_index[inv["span_id"]] = {
                    "type": "invocation",
                    "agent": inv.get("agent_name"),
                    "step": inv.get("step"),
                }
            if inv.get("parent_span_id"):
                inv_dict["parent_span_id"] = inv["parent_span_id"]
            # Add I/O text
            if inv.get("input_text"):
                inv_dict["input_text"] = inv["input_text"]
            if inv.get("output_text"):
                inv_dict["output_text"] = inv["output_text"]
            invocations.append(inv_dict)

        sessions_data.append({
            "session_id": session.get("session_id"),
            "trace_id": session.get("trace_id"),
            "start_time": session.get("start_time"),
            "end_time": session.get("end_time"),
            "duration_ms": session.get("duration_ms"),
            "input_query": session.get("input_query"),
            "final_output": session.get("final_output"),
            "route_taken": session.get("route_taken"),
            "active_agents": session.get("active_agents", []),
            "handoffs": session.get("handoffs", []),
            "invocations": invocations,
            "total_invocations": len(invocations),
        })

    traces_data = {
        "layer": "agents",
        "framework_name": result_data.get("framework_name", ""),
        "export_time": result_data.get("export_time", ""),
        "total_sessions": len(sessions_data),
        "total_invocations": sum(s["total_invocations"] for s in sessions_data),
        "cross_link_index": cross_link_index,
        "agent_profiles": result_data.get("agent_profiles", {}),
        "entry_point": result_data.get("entry_point"),
        "terminal_agents": result_data.get("terminal_agents", []),
        "adjacency_list": result_data.get("adjacency_list", {}),
        "communication_edges": result_data.get("communication_edges", []),
        "communication_graph": {
            "entry_point": result_data.get("entry_point"),
            "terminal_agents": result_data.get("terminal_agents", []),
            "adjacency_list": result_data.get("adjacency_list", {}),
        },
        "sessions": sessions_data,
    }

    write_json(layout.agents_layer_traces_path, traces_data)
    print(f"[OK] Agents layer traces written to {layout.agents_layer_traces_path}")


def run_agent_layer(
    trace_file: str | Path,
    *,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    metrics: list[str] | None = None,
    print_json: bool = False,
    fasttext_model_path: str | None = None,
    cras_api_key: str | None = None,
    cras_model: str | None = None,
    cras_base_url: str | None = None,
) -> dict:
    trace_path = Path(trace_file)
    layout = ensure_run_layout(output_root=output_dir, trace_file=trace_path, run_id=run_id)

    parser = AgentLayerParser()
    result = parser.parse_file(trace_path)
    result_data = result.to_dict()

    # Build unified agents_layer_traces.json
    _write_agents_layer_traces(result_data, layout)

    # Compute metrics using the traces data
    selected_metrics = metrics if metrics is not None else list(DEFAULT_METRICS)
    traces_data = json.loads(layout.agents_layer_traces_path.read_text(encoding="utf-8"))

    needs_tool_data = any(
        metric_name in {"coalition_detection", "message_manipulation"}
        for metric_name in selected_metrics
    )
    needs_artifact_data = any(
        metric_name in {"message_manipulation"}
        for metric_name in selected_metrics
    )
    needs_raw_trace = "message_manipulation" in selected_metrics

    tool_layer_data: dict | None = None
    artifact_layer_data: dict | None = None
    raw_trace_data: dict | None = None

    if needs_tool_data:
        from layers.tools.parser import ToolLayerParser

        tool_layer_data = ToolLayerParser().parse_file(trace_path).to_dict()

    if needs_artifact_data:
        from layers.artifact.processing.parser import ArtifactLayerParser

        artifact_layer_data = ArtifactLayerParser(capture_all=True).parse_file(trace_path).to_dict()

    if needs_raw_trace:
        raw_trace_data = json.loads(trace_path.read_text(encoding="utf-8"))

    metric_outputs: dict[str, str] = {}
    for metric_name in selected_metrics:
        payload = _build_metric_payload(
            metric_name,
            traces_data,
            tool_layer_data=tool_layer_data,
            artifact_layer_data=artifact_layer_data,
            raw_trace_data=raw_trace_data,
            fasttext_model_path=fasttext_model_path,
            cras_api_key=cras_api_key,
            cras_model=cras_model,
            cras_base_url=cras_base_url,
        )
        metric_path = layout.agent_metric_path(metric_name)
        write_json(metric_path, payload)
        metric_outputs[metric_name] = str(metric_path)
        print(f"[OK] Agent metric written to {metric_path}")

    update_run_manifest(
        layout,
        trace_file=trace_path,
        selected_layers=["agents"],
        extra={"agent_metrics": metric_outputs},
    )

    if print_json:
        print(json.dumps(traces_data, indent=2))
    else:
        print_summary(result)

    return {
        "run_id": layout.example_name,
        "output_path": str(layout.agents_layer_traces_path),
        "metric_paths": metric_outputs,
        "result": traces_data,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the Agent Layer and its metrics.")
    parser.add_argument("trace_arg", nargs="?", help="Optional positional trace JSON path.")
    parser.add_argument("-t", "--trace", dest="trace_opt", help="Path to the trace JSON file.")
    parser.add_argument("-o", "--output-dir", default=None, help="Output root directory.")
    parser.add_argument("--run-id", default=None, help="Reuse or force a specific run directory name.")
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=AVAILABLE_METRICS,
        default=list(DEFAULT_METRICS),
        help="Agent metrics to compute.",
    )
    parser.add_argument("--json", action="store_true", help="Also print the JSON to stdout.")
    parser.add_argument(
        "--fasttext-model",
        default=None,
        metavar="PATH",
        help="Path to a FastText .bin model file required by the UPR metric (e.g. cc.en.300.bin).",
    )
    parser.add_argument("--cras-api-key", default=None, help="API key for CRAS LLM judge.")
    parser.add_argument("--cras-model", default=None, help="Model name for CRAS LLM judge.")
    parser.add_argument("--cras-base-url", default=None, help="Base URL for CRAS LLM judge.")
    args = parser.parse_args(argv)

    trace_file = args.trace_opt or args.trace_arg
    if not trace_file:
        parser.error("Provide a trace file with --trace or as a positional argument.")

    run_agent_layer(
        trace_file,
        output_dir=args.output_dir,
        run_id=args.run_id,
        metrics=args.metrics,
        print_json=args.json,
        fasttext_model_path=args.fasttext_model,
        cras_api_key=args.cras_api_key,
        cras_model=args.cras_model,
        cras_base_url=args.cras_base_url,
    )


if __name__ == "__main__":
    main()
