"""
Agent Layer — Parse a trace and produce the Agent Layer output.

Usage:
    python main.py trace.json
    python main.py trace.json --json
    python main.py trace.json -o agent_layer_output.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

from parser import AgentLayerParser
from printer import print_summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Agent Layer parser for MASEF trace files."
    )
    ap.add_argument("trace", type=Path, help="Path to the trace JSON file.")
    ap.add_argument(
        "--json",
        action="store_true",
        help="Output the parsed result as JSON instead of a human-readable summary.",
    )
    ap.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help="Write JSON output to this file (implies --json).",
    )
    args = ap.parse_args(argv)

    parser = AgentLayerParser()
    result = parser.parse_file(args.trace)

    if args.output:
        args.output.write_text(result.to_json(), encoding="utf-8")
        print(f"✓ Agent Layer output written to {args.output}")
    elif args.json:
        print(result.to_json())
    else:
        print_summary(result)


if __name__ == "__main__":
    main()
