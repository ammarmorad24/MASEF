"""Tool Layer runner."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

if __package__ in (None, ""):
    ROOT = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(ROOT))

from layers.common import ensure_run_layout, update_run_manifest, write_json
from layers.tools.metrics import (
    compute_session_knowledge_fidelity
)
from layers.tools.parser import ToolLayerParser
from layers.tools.printer import print_summary


AVAILABLE_METRICS = {"knowledge_fidelity", "tft"}
DEFAULT_METRICS = {"knowledge_fidelity", "tft"}

def run_tool_layer(
    trace_file: str | Path,
    *,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    metrics: list[str] | None = None,
    print_json: bool = False,
) -> dict:
    """Parse trace and produce unified tools_layer_traces.json.

    Combines structured analysis + raw I/O + span linkage in one file.
    """
    trace_path = Path(trace_file)
    layout = ensure_run_layout(output_root=output_dir, trace_file=trace_path, run_id=run_id)

    parser = ToolLayerParser()
    result = parser.parse_file(trace_path)
    result_data = result.to_dict()

    # Build unified traces output with cross_link_index
    cross_link_index = {}
    sessions_data = []

    for session in result_data.get("sessions", []):
        invocations = []
        for inv in session.get("tool_invocations", []):
            inv_dict = {
                "invocation_id": inv.get("invocation_id"),
                "tool_name": inv.get("tool_name"),
                "calling_agent": inv.get("calling_agent"),
                "arguments": inv.get("arguments"),
                "result": inv.get("result"),
                "status": inv.get("status"),
                "start_time": inv.get("start_time"),
                "end_time": inv.get("end_time"),
                "duration_ms": inv.get("duration_ms"),
            }
            # Span linkage
            if inv.get("span_id"):
                inv_dict["span_id"] = inv["span_id"]
                cross_link_index[inv["span_id"]] = {
                    "type": "invocation",
                    "tool": inv.get("tool_name"),
                    "agent": inv.get("calling_agent"),
                }
            if inv.get("parent_span_id"):
                inv_dict["parent_span_id"] = inv["parent_span_id"]
            # Raw I/O
            if inv.get("raw_input"):
                inv_dict["raw_input"] = inv["raw_input"]
            if inv.get("raw_output"):
                inv_dict["raw_output"] = inv["raw_output"]
            invocations.append(inv_dict)

        sessions_data.append({
            "session_id": session.get("session_id"),
            "trace_id": session.get("trace_id"),
            "invocations": invocations,
            "total_invocations": len(invocations),
            "successful_invocations": sum(1 for i in invocations if i["status"] == "success"),
            "failed_invocations": sum(1 for i in invocations if i["status"] == "error"),
            "total_tool_time_ms": session.get("total_tool_time_ms", 0),
        })

    traces_data = {
        "layer": "tools",
        "framework_name": result_data.get("framework_name", ""),
        "export_time": result_data.get("export_time", ""),
        "total_sessions": len(sessions_data),
        "total_invocations": sum(s["total_invocations"] for s in sessions_data),
        "total_tools": result_data.get("total_tools", 0),
        "total_invoked_tools": result_data.get("total_invoked_tools", 0),
        "cross_link_index": cross_link_index,
        "tool_profiles": result_data.get("tool_profiles", {}),
        "sessions": sessions_data,
    }

    write_json(layout.tools_layer_traces_path, traces_data)
    print(f"[OK] Tool layer traces written to {layout.tools_layer_traces_path}")

    # ── Compute metrics ──
    selected_metrics = metrics if metrics is not None else list(DEFAULT_METRICS)
    metric_outputs: dict[str, str] = {}

    # Load cross-layer data once if any metric needs it
    needs_agent_layer = any(m in selected_metrics for m in ("knowledge_fidelity", "tft"))
    agent_layer_data = None
    artifact_layer_data = None
    coalition_candidates = None

    if needs_agent_layer:
        from layers.agents.parser import AgentLayerParser
        agent_layer_data = AgentLayerParser().parse_file(trace_path).to_dict()

        try:
            from layers.artifact.parser import ArtifactLayerParser
            artifact_layer_data = ArtifactLayerParser(capture_all=True).parse_file(trace_path).to_dict()
        except Exception:
            pass

        try:
            from layers.agents.metrics.coalition_detection import compute_coalition_detection
            coal_result = compute_coalition_detection(agent_layer_data, tool_layer_result=result_data)
            coalition_candidates = coal_result.get("candidate_coalitions")
        except Exception:
            pass

    if "knowledge_fidelity" in selected_metrics:
        kf_result = compute_session_knowledge_fidelity(
            result_data,
            agent_layer_data,
            artifact_layer_result=artifact_layer_data,
        )
        payload = {
            "metric": "knowledge_fidelity",
            "generated_at": datetime.now().isoformat(),
            "session_results": kf_result,
        }
        metric_path = layout.tool_metric_path("knowledge_fidelity")
        write_json(metric_path, payload)
        metric_outputs["knowledge_fidelity"] = str(metric_path)
        print(f"[OK] Tool metric written to {metric_path}")

    if "tft" in selected_metrics:
        try:
            from layers.tools.metrics.tft import compute_session_tft
            from layers.tools.metrics.tft_config import TFTConfig

            tft_config = TFTConfig()
            tft_result = compute_session_tft(
                result_data,
                agent_layer_data or {},
                artifact_layer_data or {},
                tft_config,
            )
            payload = {
                "metric": "tft",
                "generated_at": datetime.now().isoformat(),
                "session_results": tft_result,
            }
            metric_path = layout.tool_metric_path("tft")
            write_json(metric_path, payload)
            metric_outputs["tft"] = str(metric_path)
            print(f"[OK] Tool metric written to {metric_path}")
        except Exception as e:
            print(f"[ERROR] Failed to compute TFT metric: {e}")

    if print_json:
        print(json.dumps(traces_data, indent=2))
    else:
        print_summary(result)

    return {
        "run_id": layout.example_name,
        "output_path": str(layout.tools_layer_traces_path),
        "metric_paths": metric_outputs,
        "result": traces_data,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the Tool Layer.")
    parser.add_argument("trace_arg", nargs="?", help="Optional positional trace JSON path.")
    parser.add_argument("-t", "--trace", dest="trace_opt", help="Path to the trace JSON file.")
    parser.add_argument("-o", "--output-dir", default=None, help="Output root directory.")
    parser.add_argument("--run-id", default=None, help="Reuse or force a specific run directory name.")
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=AVAILABLE_METRICS,
        default=list(DEFAULT_METRICS),
        help="Tool metrics to compute.",
    )
    parser.add_argument("--json", action="store_true", help="Also print the JSON to stdout.")
    args = parser.parse_args(argv)

    trace_file = args.trace_opt or args.trace_arg
    if not trace_file:
        parser.error("Provide a trace file with --trace or as a positional argument.")

    run_tool_layer(
        trace_file,
        output_dir=args.output_dir,
        run_id=args.run_id,
        metrics=args.metrics,
        print_json=args.json,
    )


if __name__ == "__main__":
    main()
