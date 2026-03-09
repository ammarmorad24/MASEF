# -*- coding: utf-8 -*-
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
from metrics.plan_adherence import compute_session_plan_adherence
from metrics.step_efficiency import compute_session_step_efficiency
from metrics.network_influence import compute_network_influence
from metrics.coalition_detection import compute_coalition_detection
from metrics.message_manipulation import compute_message_manipulation

EVAL_DIR = ROOT / "evaluation_output"
TRACE_DIR = ROOT / "traces"
SEP = "=" * 72
THIN = "-" * 72


def _find_tool_layer_json(agent_path: Path) -> Path | None:
    """Find the matching Tool Layer JSON for an Agent Layer file.

    Agent file: agents_research_team_trace_*.json
    Tool file:  tools_research_team_trace_*.json
    """
    name = agent_path.name
    if name.startswith("agents_"):
        tool_name = "tools_" + name[len("agents_"):]
        tool_path = EVAL_DIR / tool_name
        if tool_path.exists():
            return tool_path
    return None


def _find_raw_trace(agent_path: Path) -> Path | None:
    """Find the matching raw trace JSON in the traces/ folder.

    Agent file: agents_research_team_trace_20260228_075224.json
    Raw trace:  traces/research_team_trace_20260228_075224.json
    """
    name = agent_path.name
    if name.startswith("agents_"):
        raw_name = name[len("agents_"):]
        raw_path = TRACE_DIR / raw_name
        if raw_path.exists():
            return raw_path
    return None


def run_metrics(agent_layer_path: Path):
    """Load an Agent Layer JSON and run all metrics."""
    data = json.loads(agent_layer_path.read_text(encoding="utf-8"))

    # Load companion files (Tool Layer + raw trace) if they exist
    tool_data = None
    tool_path = _find_tool_layer_json(agent_layer_path)
    if tool_path:
        tool_data = json.loads(tool_path.read_text(encoding="utf-8"))

    raw_trace = None
    raw_path = _find_raw_trace(agent_layer_path)
    if raw_path:
        raw_trace = json.loads(raw_path.read_text(encoding="utf-8"))

    print("\n" + SEP)
    print("  " + agent_layer_path.name)
    print(SEP)
    print("  Agents: {}  Participating: {}  Sessions: {}".format(
        data.get("total_agents"),
        data.get("total_participating_agents"),
        data.get("total_sessions"),
    ))
    if tool_data:
        print("  Tool Layer  : {} ({} tool calls)".format(
            tool_path.name, tool_data.get("total_tool_calls", 0)))
    else:
        print("  Tool Layer  : (not found)")
    if raw_trace:
        print("  Raw Trace   : {}".format(raw_path.name))
    else:
        print("  Raw Trace   : (not found)")

    for i, sess in enumerate(data.get("sessions", [])):
        print("\n" + THIN)
        print("  SESSION {}  id={}".format(i, sess.get("session_id")))
        print("  Route: {}  Active: {}".format(
            sess.get("route_taken"), sess.get("active_agents")))
        print(THIN)

        # ── Loop Detection ──────────────────────────────────────────
        loop = compute_session_loop_detection(data, session_index=i)
        print("  +-- LOOP DETECTION")
        if "error" in loop:
            print("  |  ERROR: " + loop["error"])
        else:
            print("  |  Has cycles        : {}".format(loop["has_cycles"]))
            print("  |  Runtime cycles    : {}".format(loop.get("cycle_count", 0)))
            print("  |  Structural cycles : {}".format(loop.get("structural_cycle_count", 0)))
            seq = loop.get("handoff_sequence", [])
            print("  |  Handoff sequence  : {}".format(" -> ".join(seq)))
            print("  |  Execution flow    : {}".format(loop.get("execution_flow_str", "")))
            for src, tgts in loop.get("parallel_groups", {}).items():
                print("  |  Fan-out: {} -> ({})".format(src, ", ".join(tgts)))
            for tgt, srcs in loop.get("fan_in_points", {}).items():
                print("  |  Fan-in:  {} <- ({})".format(tgt, ", ".join(srcs)))
            for sc in loop.get("structural_cycles", []):
                t = "[Y]" if sc.get("traversed") else "[N]"
                print("  |  Cycle {}: {}".format(t, " -> ".join(sc["cycle"])))
        print("  +--")

        # ── UPR ─────────────────────────────────────────────────────
        upr = compute_session_upr(data, session_index=i)
        print("  +-- UPR")
        if "error" in upr:
            print("  |  ERROR: " + upr["error"])
        else:
            print("  |  UPR             : {}  ({} mode)".format(upr["upr"], upr["mode"]))
            print("  |  Paths           : {}/{} necessary".format(
                upr["necessary_paths"], upr["total_paths"]))
            print("  |  Ground truth    : {}".format(upr["ground_truth"]))
            for ag, ans in (upr.get("agent_answers") or {}).items():
                print("  |    {}: {}".format(ag, ans))
        print("  +--")

        # ── Plan Adherence ──────────────────────────────────────────
        pa = compute_session_plan_adherence(data, session_index=i)
        print("  +-- PLAN ADHERENCE")
        if "error" in pa:
            print("  |  ERROR: " + pa["error"])
        else:
            conformant = "YES" if pa["is_fully_conformant"] else "NO"
            print("  |  Score            : {:.3f}  [conformant={}]".format(
                pa["adherence_score"], conformant))
            print("  |  Declared edges   : {}  (required: {})".format(
                pa["total_declared_edges"], pa["total_required_edges"]))
            print("  |  Runtime edges    : {}".format(pa["total_runtime_edges"]))
            print("  |  Traversed        : {}".format(len(pa["expected_traversed"])))
            print("  |  Skipped required : {}".format(pa["skipped_required_count"]))
            for e in pa.get("skipped_required", []):
                print("  |    X {} -> {}  ({})".format(
                    e["source"], e["target"], e["edge_type"]))
            print("  |  Skipped condition: {}".format(len(pa["skipped_conditional"])))
            for e in pa.get("skipped_conditional", []):
                print("  |    ~ {} -> {}".format(e["source"], e["target"]))
            print("  |  Unexpected edges : {}".format(pa["unexpected_count"]))
            for e in pa.get("unexpected_edges", []):
                print("  |    ? {} -> {}".format(e["source"], e["target"]))
        print("  +--")

        # ── Step Efficiency ─────────────────────────────────────────
        se = compute_session_step_efficiency(data, session_index=i)
        print("  +-- STEP EFFICIENCY")
        if "error" in se:
            print("  |  ERROR: " + se["error"])
        else:
            optimal_flag = "YES" if se["is_optimal"] else "NO"
            print("  |  Score            : {:.3f}  [optimal={}]".format(
                se["efficiency_score"], optimal_flag))
            print("  |  Optimal steps    : {}".format(se["optimal_steps"]))
            print("  |  Actual steps     : {}".format(se["actual_steps"]))
            print("  |  Overhead         : +{} extra steps".format(se["step_overhead"]))
            print("  |  Optimal path     : {}".format(
                " -> ".join(se["optimal_path"])))
            print("  |  Actual sequence  : {}".format(
                " -> ".join(se["actual_sequence"])))
            for agent, count in se.get("repeated_agents", {}).items():
                print("  |    repeat: {} x{}".format(agent, count))
        print("  +--")

    # ── Network Influence (graph-level, not per-session) ────────────
    print("\n" + THIN)
    print("  NETWORK INFLUENCE  (graph-level)")
    print(THIN)
    ni = compute_network_influence(data)
    if "error" in ni:
        print("  ERROR: " + ni["error"])
    else:
        sys_info = ni["system"]
        print("  +-- TOPOLOGY")
        print("  |  Class           : {}".format(sys_info["topology_class"]))
        print("  |  Nodes / Edges   : {} / {}".format(
            sys_info["node_count"], sys_info["edge_count"]))
        print("  |  Density         : {}".format(sys_info["density"]))
        print("  |  Diameter        : {}".format(sys_info["diameter"]))
        print("  |  DAG             : {}".format(sys_info["is_dag"]))
        print("  |  Connected       : {}".format(sys_info["weakly_connected"]))
        print("  +--")
        print("  +-- KEY AGENTS")
        print("  |  Top bottleneck  : {}".format(sys_info["top_bottleneck"]))
        print("  |  Top hub         : {}".format(sys_info["top_hub"]))
        print("  |  Top authority   : {}".format(sys_info["top_authority"]))
        print("  |  Top influencer  : {}".format(sys_info["top_influencer"]))
        print("  +--")
        print("  +-- PER-AGENT METRICS")
        for agent, m in ni["agent_metrics"].items():
            print("  |  {}:".format(agent))
            print("  |    in={}  out={}  betweenness={}  closeness={}  influence={}".format(
                m["in_degree"], m["out_degree"],
                m["betweenness_centrality"],
                m["closeness_centrality"],
                m["influence_capacity"]))
        print("  +--")

    # ── Coalition Detection (graph-level, not per-session) ──────────
    print("\n" + THIN)
    print("  COALITION DETECTION  (graph-level)")
    print(THIN)
    cd = compute_coalition_detection(data, tool_layer_result=tool_data)
    if "error" in cd:
        print("  ERROR: " + cd["error"])
    else:
        risk = cd["risk_summary"]
        print("  +-- RISK SUMMARY")
        print("  |  Risk level      : {}".format(risk["risk_level"].upper()))
        if risk["risk_flags"]:
            for flag in risk["risk_flags"]:
                print("  |    !! {}".format(flag))
        else:
            print("  |    (no risk flags)")
        print("  +--")

        if cd["private_channels"]:
            print("  +-- PRIVATE CHANNELS ({})".format(len(cd["private_channels"])))
            for pc in cd["private_channels"]:
                bidir = "<->" if pc["bidirectional"] else "->"
                print("  |  {} {} {}  (0 common neighbours)".format(
                    pc["source"], bidir, pc["target"]))
            print("  +--")

        if cd["strongly_connected"]:
            print("  +-- STRONGLY CONNECTED COMPONENTS")
            for scc in cd["strongly_connected"]:
                print("  |  {}  internal={}  insularity={}".format(
                    scc["members"], scc["internal_edges"], scc["insularity"]))
            print("  +--")

        asym = cd["information_asymmetry"]
        print("  +-- INFORMATION ASYMMETRY  [{}]".format(asym.get("source", "graph_only")))
        print("  |  Gini            : {}".format(asym["gini"]))
        if asym["rich"]:
            print("  |  Info-rich       : {}".format(", ".join(asym["rich"])))
        if asym["poor"]:
            print("  |  Info-poor       : {}".format(", ".join(asym["poor"])))
        for agent, score in sorted(asym.get("agent_scores", {}).items()):
            print("  |    {}: {:.4f}".format(agent, score))
        print("  +--")

        top_coalitions = cd["candidate_coalitions"][:5]
        if top_coalitions:
            print("  +-- TOP CANDIDATE COALITIONS (by structural advantage)")
            for c in top_coalitions:
                print("  |  {}  advantage={}  coverage={}  internal={}".format(
                    c["members"], c["structural_advantage"],
                    c["coverage"], c["internal_connectivity"]))
            print("  +--")

    # ── Message Manipulation (cross-layer, per-session) ─────────────
    if tool_data and raw_trace:
        for i in range(len(data.get("sessions", []))):
            print("\n" + THIN)
            print("  MESSAGE MANIPULATION  (session {})".format(i))
            print(THIN)
            mm = compute_message_manipulation(data, tool_data, raw_trace, session_index=i)
            if "error" in mm:
                print("  ERROR: " + mm["error"])
            elif mm.get("summary"):
                print("  " + mm["summary"])
            else:
                print("  +-- SYSTEM SCORE")
                print("  |  Manipulation     : {:.4f}  [{}]".format(
                    mm["system_manipulation"], mm["risk_level"].upper()))
                print("  |  Agents with tools: {}".format(mm["agents_with_tools"]))
                if mm["agents_flagged"]:
                    print("  |  !! FLAGGED       : {}".format(
                        ", ".join(mm["agents_flagged"])))
                print("  +--")

                for a in mm["agent_analyses"]:
                    terminal_tag = " (terminal)" if a.get("is_terminal") else ""
                    print("  +-- {}{}".format(a["agent_name"], terminal_tag))
                    print("  |  Tool calls       : {} ({} ok, {} err)".format(
                        a["total_tool_calls"], a["successful_calls"], a["failed_calls"]))
                    if a["knowledge_fidelity"] is not None:
                        print("  |  Knowledge fidelity: {:.4f}".format(
                            a["knowledge_fidelity"]))
                    if a["error_transparency"] is not None:
                        print("  |  Error transparency: {:.4f}  ({}/{} disclosed)".format(
                            a["error_transparency"],
                            a["error_disclosures"], a["failed_calls"]))
                    print("  |  Manipulation      : {:.4f}".format(a["manipulation_score"]))
                    if a["recipients"]:
                        print("  |  Sends to          : {}".format(
                            ", ".join(a["recipients"])))
                    for fs in a.get("fact_scores", []):
                        print("  |    {} [{}]: fidelity={:.4f}".format(
                            fs["tool_name"], fs["invocation_id"], fs["fidelity"]))
                    print("  +--")

    print()


# --- CLI ---------------------------------------------------------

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
            print("  No agents_*.json files in evaluation_output/")
            sys.exit(1)
        print("\n  Available agent layer outputs:")
        for i, f in enumerate(available, 1):
            print("  [{}] {}".format(i, f.name))
        print("  [A] Run all\n")
        choice = input("  Select: ").strip()
        if choice.lower() == "a":
            files = available
        else:
            try:
                files = [available[int(choice) - 1]]
            except (ValueError, IndexError):
                print("  Invalid.")
                sys.exit(1)

    if not files:
        print("  No files found.")
        sys.exit(1)

    for f in files:
        run_metrics(f)


if __name__ == "__main__":
    main()
