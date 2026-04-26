"""Performance Layer runner and metric executor."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

if __package__ in (None, ""):
    ROOT = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(ROOT))

from layers.performance.metrics import (
    AVAILABLE_METRICS,
    DEFAULT_METRICS,
    compute_latency_analysis,
    compute_throughput,
    compute_resource_utilization,
    compute_cost_analysis,
    compute_scalability_analysis,
)
from layers.performance.parser import PerformanceLayerParser
from layers.performance.printer import print_summary, print_metric_summary
from layers.common import ensure_run_layout, update_run_manifest, write_json


_METRIC_FUNCTIONS = {
    "latency": compute_latency_analysis,
    "throughput": compute_throughput,
    "resource_utilization": compute_resource_utilization,
    "cost_analysis": compute_cost_analysis,
    "scalability": compute_scalability_analysis,
}


def run_performance_layer(
    trace_file: str | Path,
    *,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    metrics: list[str] | None = None,
    print_json: bool = False,
    runtime_monitoring: dict | None = None,
) -> dict:
    """Run the Performance Layer: parse traces, compute metrics, write outputs."""
    trace_path = Path(trace_file)
    layout = ensure_run_layout(output_root=output_dir, trace_file=trace_path, run_id=run_id)

    # Locate agents layer traces for cross-layer span-agent mapping
    agents_traces_path = layout.agents_layer_traces_path
    if not agents_traces_path.exists():
        agents_traces_path = None

    parser = PerformanceLayerParser()
    result = parser.parse_file(trace_path)

    # Inject runtime monitoring data if available
    if runtime_monitoring is not None:
        result.runtime_monitoring = runtime_monitoring

    result_data = result.to_dict()

    # Write performance_layer_traces.json
    traces_path = layout.performance_layer_traces_path
    write_json(traces_path, result_data)
    print(f"[OK] Performance layer traces written to {traces_path}")

    # Compute selected metrics
    selected_metrics = metrics if metrics is not None else list(DEFAULT_METRICS)
    traces_data = result_data  # Already a dict

    metric_outputs: dict[str, str] = {}
    for metric_name in selected_metrics:
        func = _METRIC_FUNCTIONS.get(metric_name)
        if func is None:
            print(f"[WARN] Unknown metric: {metric_name}, skipping.")
            continue

        # Build kwargs per metric
        kwargs = {}
        if metric_name == "scalability":
            kwargs["output_dir"] = output_dir or "evaluation_output"
            kwargs["current_run_id"] = layout.example_name
        if metric_name == "cost_analysis":
            kwargs["pricing_overrides"] = None

        payload = func(traces_data, **kwargs)
        payload["metric"] = metric_name
        payload["generated_at"] = datetime.now().isoformat()

        metric_path = layout.performance_metric_path(metric_name)
        write_json(metric_path, payload)
        metric_outputs[metric_name] = str(metric_path)
        print_metric_summary(metric_name, payload)
        print(f"[OK] Performance metric written to {metric_path}")

    # Update manifest
    update_run_manifest(
        layout,
        trace_file=trace_path,
        selected_layers=["performance"],
        extra={
            "performance_metrics": metric_outputs,
            "paths": {
                **({
                    k: str(v)
                    for k, v in layout.__dict__.items()
                    if k.endswith("_path") and "performance" in k
                }),
            },
        },
    )

    if print_json:
        print(json.dumps(traces_data, indent=2))
    else:
        print_summary(result_data)

    return {
        "run_id": layout.example_name,
        "output_path": str(traces_path),
        "metric_paths": metric_outputs,
        "result": traces_data,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the Performance Layer and its metrics.")
    parser.add_argument("trace_arg", nargs="?", help="Optional positional trace JSON path.")
    parser.add_argument("-t", "--trace", dest="trace_opt", help="Path to the trace JSON file.")
    parser.add_argument("-o", "--output-dir", default=None, help="Output root directory.")
    parser.add_argument("--run-id", default=None, help="Reuse or force a specific run directory name.")
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=list(AVAILABLE_METRICS),
        default=list(DEFAULT_METRICS),
        help="Performance metrics to compute.",
    )
    parser.add_argument("--json", action="store_true", help="Also print the JSON to stdout.")
    args = parser.parse_args(argv)

    trace_file = args.trace_opt or args.trace_arg
    if not trace_file:
        parser.error("Provide a trace file with --trace or as a positional argument.")

    run_performance_layer(
        trace_file,
        output_dir=args.output_dir,
        run_id=args.run_id,
        metrics=args.metrics,
        print_json=args.json,
    )


if __name__ == "__main__":
    main()
