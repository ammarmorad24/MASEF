"""
Run metrics on an existing Agent Layer JSON from evaluation_output/.

Usage:
    python test_metrics.py                              # pick interactively
    python test_metrics.py --file agents_*.json       # specific file
    python test_metrics.py --all                        # all agent layer JSONs
"""

from __future__ import annotations

import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from metrics.loop_detection import compute_session_loop_detection
from metrics.upr import compute_session_upr

EVAL_DIR = ROOT / "evaluation_output"
SEP = "=" * 72
THIN = "-" * 72


def run_metrics(agent_layer_path: Path):
    """Load an Agent Layer JSON and run both metrics on every session."""
    data = json.loads(agent_layer_path.read_text(encoding="utf-8"))

    print(f"\n{SEP}")
    print(f"  {agent_layer_path.name}")
    print(SEP)
    print(f"  Agents: {data.get('total_agents')}  "
          f"Participating: {data.get('total_participating_agents')}  "
          f"Sessions: {data.get('total_sessions')}")

    for i, sess in enumerate(data.get("sessions", [])):
        print(f"\n{THIN}")
        print(f"  SESSION {i}  id={sess.get('session_id')}")
        print(f"  Route: {sess.get('route_taken')}  Active: {sess.get('active_agents')}")
        print(THIN)

        # ── Loop Detection ──
        loop = compute_session_loop_detection(data, session_index=i)
        print(f"  ┌── LOOP DETECTION")
        if "error" in loop:
            print(f"  │  ERROR: {loop['error']}")
        else:
            print(f"  │  Has cycles        : {loop['has_cycles']}")
            print(f"  │  Runtime cycles    : {loop['cycle_count']}")
            print(f"  │  Structural cycles : {loop['structural_cycle_count']}")
            print(f"  │  Handoff sequence  : {' → '.join(loop['handoff_sequence'])}")
            print(f"  │  Execution flow    : {loop['execution_flow_str']}")
            for src, tgts in loop.get("parallel_groups", {}).items():
                print(f"  │  Fan-out: {src} → ({', '.join(tgts)})")
            for tgt, srcs in loop.get("fan_in_points", {}).items():
                print(f"  │  Fan-in:  {tgt} ← ({', '.join(srcs)})")
            for sc in loop.get("structural_cycles", []):
                t = "✓" if sc.get("traversed") else "✗"
                print(f"  │  Cycle [{t}]: {' → '.join(sc['cycle'])}")
        print(f"  └──")

        # ── UPR ──
        upr = compute_session_upr(data, session_index=i)
        print(f"  ┌── UPR")
        if "error" in upr:
            print(f"  │  ERROR: {upr['error']}")
        else:
            print(f"  │  UPR             : {upr['upr']}  ({upr['mode']} mode)")
            print(f"  │  Paths           : {upr['necessary_paths']}/{upr['total_paths']} necessary")
            print(f"  │  Ground truth    : {upr['ground_truth']}")
            for ag, ans in (upr.get("agent_answers") or {}).items():
                print(f"  │    {ag}: {ans}")
        print(f"  └──")

    print()


# ─── CLI ──────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Run metrics on Agent Layer JSON.")
    ap.add_argument("--file", "-f", type=Path, help="Path to an agent layer JSON.")
    ap.add_argument("--all", action="store_true", help="Run on all agents_*.json files.")
    args = ap.parse_args()

    if args.file:
        files = [args.file]
    elif args.all:
        files = sorted(EVAL_DIR.glob("agents_*.json"))
    else:
        available = sorted(EVAL_DIR.glob("agents_*.json"))
        if not available:
            print("  No agents_*.json files in evaluation_output/"); sys.exit(1)
        print("\n  Available agent layer outputs:")
        for i, f in enumerate(available, 1):
            print(f"  [{i}] {f.name}")
        print(f"  [A] Run all\n")
        choice = input("  Select: ").strip()
        if choice.lower() == "a":
            files = available
        else:
            try:
                files = [available[int(choice) - 1]]
            except (ValueError, IndexError):
                print("  Invalid."); sys.exit(1)

    if not files:
        print("  No files found."); sys.exit(1)

    for f in files:
        run_metrics(f)


if __name__ == "__main__":
    main()
