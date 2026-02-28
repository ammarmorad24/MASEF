"""
Agent Layer — Parse a trace and produce the Agent Layer output.

Always saves JSON to evaluation_output/agents_<trace_name>.json

Usage:
    python main.py trace.json
    python main.py trace.json --json       (also print to stdout)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from parser import AgentLayerParser
from printer import print_summary

# evaluation_output/ lives at the project root (two levels up from layers/agents/)
EVAL_DIR = Path(__file__).resolve().parent.parent.parent / "evaluation_output"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Agent Layer parser for MASEF trace files."
    )
    ap.add_argument("trace", type=Path, help="Path to the trace JSON file.")
    ap.add_argument(
        "--json",
        action="store_true",
        help="Also print the JSON to stdout.",
    )
    args = ap.parse_args(argv)

    parser = AgentLayerParser()
    result = parser.parse_file(args.trace)

    # Always save to evaluation_output/agents_<same name>.json
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EVAL_DIR / f"agents_{args.trace.stem}.json"
    out_path.write_text(result.to_json(), encoding="utf-8")
    print(f"✓ Agent Layer output written to {out_path}")

    if args.json:
        print(result.to_json())
    else:
        print_summary(result)


if __name__ == "__main__":
    main()
