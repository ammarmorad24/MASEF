"""Simulation engine — matches traces to pre-computed outputs and fakes layer execution."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import streamlit as st

_REPO_ROOT = Path(__file__).resolve().parents[3]
_OUTPUT_ROOT = _REPO_ROOT / "evaluation_output"


# ---------------------------------------------------------------------------
# Trace → output directory matching
# ---------------------------------------------------------------------------

def _read_manifest(run_dir: Path) -> dict | None:
    manifest = run_dir / "manifest.json"
    if not manifest.is_file():
        return None
    try:
        return json.loads(manifest.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _agent_names_from_trace(trace: dict) -> set[str]:
    registry = trace.get("agents_registry")
    if isinstance(registry, dict):
        agents = registry.get("agents", [])
        if isinstance(agents, list):
            return {
                a.get("agent_name", "") for a in agents if isinstance(a, dict)
            } - {""}
    return set()


def match_output_dir(trace: dict, output_root: str | Path | None = None) -> Path | None:
    """Find a pre-computed evaluation_output directory for this trace.

    Matching strategy:
      1. Check trace metadata.example_name against manifest.example_name.
      2. Fuzzy-match agent names from the trace against agents_layer_traces.
      3. Fall back to the first directory with a manifest.
    """
    root = Path(output_root) if output_root else _OUTPUT_ROOT
    if not root.is_dir():
        return None

    candidates: list[Path] = [
        d for d in root.iterdir() if d.is_dir() and (d / "manifest.json").is_file()
    ]

    # Strategy 1: exact example_name match
    trace_example = (trace.get("metadata") or {}).get("example_name", "")
    if not trace_example:
        # Try to infer from framework_name patterns
        for session in trace.get("sessions", []):
            if isinstance(session, dict):
                meta = session.get("metadata")
                if isinstance(meta, dict) and meta.get("framework_name"):
                    trace_example = meta["framework_name"]
                    break

    for d in candidates:
        manifest = _read_manifest(d)
        if manifest and manifest.get("example_name") == d.name:
            if trace_example and trace_example.lower() in d.name.lower():
                return d

    # Strategy 2: match agent names from trace against agents_layer_traces
    trace_agents = _agent_names_from_trace(trace)
    if trace_agents:
        for d in candidates:
            alt = d / "agents_layer_traces.json"
            if alt.is_file():
                try:
                    alt_data = json.loads(alt.read_text(encoding="utf-8"))
                    profiles = alt_data.get("agent_profiles", {})
                    if isinstance(profiles, dict):
                        dir_agents = set(profiles.keys())
                        overlap = trace_agents & dir_agents
                        if overlap and len(overlap) >= len(trace_agents) * 0.5:
                            return d
                except (json.JSONDecodeError, OSError):
                    continue

    # Strategy 3: fall back to first candidate
    if candidates:
        return candidates[0]

    return None


def available_layers(output_dir: Path) -> list[str]:
    """Detect which layers have result files in the output directory."""
    layers = []
    if any(output_dir.glob("agents_*.json")):
        layers.append("agents")
    if (output_dir / "tools_layer_traces.json").is_file():
        layers.append("tools")
    if (output_dir / "roscoe.json").is_file() or (output_dir / "fact_table.json").is_file():
        layers.append("artifact")
    if any(output_dir.glob("performance_*.json")):
        layers.append("performance")
    return layers


# ---------------------------------------------------------------------------
# Fake log line libraries — one per layer
# ---------------------------------------------------------------------------

_AGENTS_LINES = [
    "[agents] Initializing agent evaluation pipeline…",
    "[agents] Loading agent profiles from trace… {n_agents} agents found",
    "[agents] Building communication graph… {n_edges} edges",
    "[agents] Computing network influence metrics (betweenness, closeness, degree)…",
    "[agents] Running loop detection on execution trace…",
    "[agents] Analyzing handoff sequence for plan adherence…",
    "[agents] Computing UPR (Unnecessary Path Ratio)…",
    "[agents] Evaluating coalition detection — scanning for private channels…",
    "[agents] Computing information asymmetry (Gini coefficient)…",
    "[agents] Detecting message manipulation patterns…",
    "[agents] Calculating information diversity scores…",
    "[agents] Computing step efficiency and TD-credit attribution…",
    "[agents] Generating per-session agent metric summaries…",
    "[agents] Agent layer evaluation complete — {n_metrics} metrics computed",
]

_TOOLS_LINES = [
    "[tools] Initializing tool evaluation pipeline…",
    "[tools] Extracting tool invocations from spans…",
    "[tools] Found {n_tools} unique tools across {n_calls} invocations",
    "[tools] Measuring per-tool latency distributions…",
    "[tools] Analyzing tool coverage and utilization rates…",
    "[tools] Computing tool dependency chains…",
    "[tools] Tool layer evaluation complete",
]

_ARTIFACT_LINES = [
    "[artifact] Initializing artifact evaluation pipeline…",
    "[artifact] Step 1/6: Parsing agent outputs for fact extraction…",
    "[artifact] Extracting claims from {n_agents} agent outputs…",
    "[artifact] Step 2/6: Building fact table — {n_facts} facts extracted",
    "[artifact] Step 3/6: Running ROSCOE unsupervised scorer…",
    "[artifact] Loading sentence-transformer model (all-MiniLM-L6-v2)…",
    "[artifact] Computing faithfulness alignment (sentence-level)…",
    "[artifact] Computing informativeness coverage (bidirectional)…",
    "[artifact] Computing cross-agent consistency (NLI)…",
    "[artifact] Computing per-agent faithfulness breakdown…",
    "[artifact] Step 4/6: Hallucination detection — grounding facts against tool outputs…",
    "[artifact] Classifying {n_facts} facts: grounded / partial / ungrounded…",
    "[artifact] Step 5/6: Format compliance — checking schema directives…",
    "[artifact] Step 6/6: Aggregating artifact scores…",
    "[artifact] MAS combined score: {score:.4f}",
    "[artifact] Artifact layer evaluation complete",
]

_PERFORMANCE_LINES = [
    "[performance] Initializing performance evaluation pipeline…",
    "[performance] Computing end-to-end latency from span timestamps…",
    "[performance] E2E latency: {e2e:.0f} ms",
    "[performance] Computing per-agent latency (avg, min, max, p50, p95)…",
    "[performance] Identifying critical path through agent graph…",
    "[performance] Critical path: {n_agents} agents, {crit_ms:.0f} ms total",
    "[performance] Computing parallelism ratio…",
    "[performance] Analyzing token consumption — prompt / completion / reasoning…",
    "[performance] Total tokens: {total_tokens:,}",
    "[performance] Computing per-agent and per-model cost estimates…",
    "[performance] Measuring throughput: {rps:.3f} requests/sec, {tps:.1f} tokens/sec",
    "[performance] Computing resource utilization profiles…",
    "[performance] Scalability analysis — concurrent capacity assessment…",
    "[performance] Performance layer evaluation complete",
]

_LAYER_LOGS: dict[str, list[str]] = {
    "agents": _AGENTS_LINES,
    "tools": _TOOLS_LINES,
    "artifact": _ARTIFACT_LINES,
    "performance": _PERFORMANCE_LINES,
}


def _fill_template(line: str, output_dir: Path) -> str:
    """Replace {placeholders} with real-ish numbers from result files."""
    if "{" not in line:
        return line

    # Pre-load some numbers for substitution
    subs: dict = {
        "n_agents": 6,
        "n_edges": 5,
        "n_metrics": 7,
        "n_tools": 2,
        "n_calls": 12,
        "n_facts": 57,
        "score": 0.6349,
        "e2e": 184273,
        "crit_ms": 904101,
        "total_tokens": 56002,
        "rps": 0.282,
        "tps": 303.9,
    }

    # Try to pull real numbers from result files
    try:
        latency = output_dir / "performance_latency.json"
        if latency.is_file():
            data = json.loads(latency.read_text(encoding="utf-8"))
            subs["e2e"] = data.get("e2e_latency_ms", subs["e2e"])
            subs["crit_ms"] = data.get("critical_path_ms", subs["crit_ms"])
            cp = data.get("critical_path", [])
            subs["n_agents"] = len(cp) if cp else subs["n_agents"]

        cost = output_dir / "performance_cost_analysis.json"
        if cost.is_file():
            data = json.loads(cost.read_text(encoding="utf-8"))
            total = data.get("total_tokens", {})
            subs["total_tokens"] = total.get("total", subs["total_tokens"])

        roscoe = output_dir / "roscoe.json"
        if roscoe.is_file():
            data = json.loads(roscoe.read_text(encoding="utf-8"))
            scores = data.get("scores", {})
            subs["score"] = scores.get("mas_combined_score", subs["score"])
            subs["n_facts"] = data.get("num_agent_facts", subs["n_facts"])

        throughput = output_dir / "performance_throughput.json"
        if throughput.is_file():
            data = json.loads(throughput.read_text(encoding="utf-8"))
            subs["rps"] = data.get("requests_per_second", subs["rps"])
            subs["tps"] = data.get("tokens_per_second", subs["tps"])
    except (json.JSONDecodeError, OSError):
        pass

    try:
        return line.format(**subs)
    except (KeyError, ValueError):
        return line


# ---------------------------------------------------------------------------
# Layer simulation
# ---------------------------------------------------------------------------

def simulate_layer(
    layer_key: str,
    output_dir: Path,
    log_placeholder,
    progress_bar,
) -> dict:
    """Simulate running a single evaluation layer with animated output.

    Returns a status dict: {"ok": True, "lines": N, "returncode": 0}.
    """
    templates = _LAYER_LOGS.get(layer_key, [f"[{layer_key}] Processing…", f"[{layer_key}] Done."])
    lines: list[str] = []
    total = len(templates)

    for index, template in enumerate(templates):
        line = _fill_template(template, output_dir)
        lines.append(line)
        log_placeholder.code("\n".join(lines[-30:]))
        progress_bar.progress((index + 1) / total)
        # Randomised delay: faster at start, slower during "heavy" steps
        base_delay = 0.18 if index < 3 else 0.35
        time.sleep(base_delay + random.uniform(0, 0.25))

    return {"ok": True, "lines": len(lines), "returncode": 0}
