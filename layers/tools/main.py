"""
Tool Layer -- Parse a trace and produce the Tool Layer output.

Always saves JSON to evaluation_output/tools_<trace_name>.json

Usage:
    python -m layers.tools.main trace.json
    python -m layers.tools.main trace.json --json       (also print to stdout)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path so `layers.tools.*` imports work
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from layers.tools.parser import ToolLayerParser
from layers.tools.printer import print_summary

# evaluation_output/ lives at the project root
EVAL_DIR = ROOT / "evaluation_output"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Tool Layer parser for MASEF trace files."
    )
    ap.add_argument("trace", type=Path, help="Path to the trace JSON file.")
    ap.add_argument(
        "--json",
        action="store_true",
        help="Also print the JSON to stdout.",
    )
    args = ap.parse_args(argv)

    parser = ToolLayerParser()
    result = parser.parse_file(args.trace)

    # Always save to evaluation_output/tools_<same name>.json
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EVAL_DIR / f"tools_{args.trace.stem}.json"
    out_path.write_text(result.to_json(), encoding="utf-8")
    print(f"[OK] Tool Layer output written to {out_path}")

    if args.json:
        print(result.to_json())
    else:
        print_summary(result)


if __name__ == "__main__":
    main()
