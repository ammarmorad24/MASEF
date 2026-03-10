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
    trace_path = Path(trace_file)
    layout = ensure_run_layout(output_root=output_dir, trace_file=trace_path, run_id=run_id)

    parser = ToolLayerParser()
    result = parser.parse_file(trace_path)
    result_data = result.to_dict()

    write_json(layout.tools_output_path, result_data)
    update_run_manifest(layout, trace_file=trace_path, selected_layers=["tools"])

    print(f"[OK] Tool layer output written to {layout.tools_output_path}")
    if print_json:
        print(result.to_json())
    else:
        print_summary(result)

    return {
        "run_id": layout.run_id,
        "output_path": str(layout.tools_output_path),
        "result": result_data,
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
