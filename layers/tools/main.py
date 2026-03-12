"""Tool Layer runner."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    ROOT = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(ROOT))

from layers.common import ensure_run_layout, update_run_manifest, write_json
from layers.tools.parser import ToolLayerParser
from layers.tools.printer import print_summary


def run_tool_layer(
    trace_file: str | Path,
    *,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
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

    update_run_manifest(layout, trace_file=trace_path, selected_layers=["tools"])

    if print_json:
        import json
        print(json.dumps(traces_data, indent=2))
    else:
        print_summary(result)

    return {
        "run_id": layout.example_name,
        "output_path": str(layout.tools_layer_traces_path),
        "result": traces_data,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the Tool Layer.")
    parser.add_argument("trace_arg", nargs="?", help="Optional positional trace JSON path.")
    parser.add_argument("-t", "--trace", dest="trace_opt", help="Path to the trace JSON file.")
    parser.add_argument("-o", "--output-dir", default=None, help="Output root directory.")
    parser.add_argument("--run-id", default=None, help="Reuse or force a specific run directory name.")
    parser.add_argument("--json", action="store_true", help="Also print the JSON to stdout.")
    args = parser.parse_args(argv)

    trace_file = args.trace_opt or args.trace_arg
    if not trace_file:
        parser.error("Provide a trace file with --trace or as a positional argument.")

    run_tool_layer(trace_file, output_dir=args.output_dir, run_id=args.run_id, print_json=args.json)


if __name__ == "__main__":
    main()
