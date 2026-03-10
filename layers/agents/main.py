"""Agent Layer runner and metric executor."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

if __package__ in (None, ""):
    ROOT = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(ROOT))

from layers.agents.metrics import compute_session_loop_detection, compute_session_upr
from layers.agents.parser import AgentLayerParser
from layers.agents.printer import print_summary
from layers.common import ensure_run_layout, update_run_manifest, write_json


AVAILABLE_METRICS = ("loop_detection", "upr")


def _build_metric_payload(metric_name: str, agent_layer_data: dict) -> dict:
    session_results = []
    sessions = agent_layer_data.get("sessions", [])
    for index, _session in enumerate(sessions):
        if metric_name == "loop_detection":
            session_results.append(compute_session_loop_detection(agent_layer_data, session_index=index))
        elif metric_name == "upr":
            session_results.append(compute_session_upr(agent_layer_data, session_index=index))
    return {
        "metric": metric_name,
        "generated_at": datetime.now().isoformat(),
        "session_results": session_results,
    }


def run_agent_layer(
    trace_file: str | Path,
    *,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    metrics: list[str] | None = None,
    print_json: bool = False,
) -> dict:
    trace_path = Path(trace_file)
    layout = ensure_run_layout(output_root=output_dir, trace_file=trace_path, run_id=run_id)

    parser = AgentLayerParser()
    result = parser.parse_file(trace_path)
    result_data = result.to_dict()

    write_json(layout.agents_output_path, result_data)
    print(f"[OK] Agent layer output written to {layout.agents_output_path}")

    selected_metrics = metrics if metrics is not None else list(AVAILABLE_METRICS)
    metric_outputs: dict[str, str] = {}
    for metric_name in selected_metrics:
        payload = _build_metric_payload(metric_name, result_data)
        metric_path = layout.agents_metrics_dir / f"{metric_name}.json"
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
        print(result.to_json())
    else:
        print_summary(result)

    return {
        "run_id": layout.run_id,
        "output_path": str(layout.agents_output_path),
        "metric_paths": metric_outputs,
        "result": result_data,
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
        default=list(AVAILABLE_METRICS),
        help="Agent metrics to compute.",
    )
    parser.add_argument("--json", action="store_true", help="Also print the JSON to stdout.")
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
    )


if __name__ == "__main__":
    main()
