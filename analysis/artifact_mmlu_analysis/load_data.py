#!/usr/bin/env python3
"""Merge MASEF scored outputs + MAST annotations into analysis-ready CSVs."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SCORED_DIR = ROOT / "evaluation_output" / "mmlu_batch_results"
RAW_DIR = ROOT / "traces" / "datasets" / "annotated_mmlu_traces"
OUT_DIR = Path(__file__).resolve().parent / "tables"

MAST_CODES = [
    "1.1", "1.2", "1.3", "1.4", "1.5",
    "2.1", "2.2", "2.3", "2.4", "2.5", "2.6",
    "3.1", "3.2", "3.3",
]

PRIMARY_METRICS = [
    "mas_consistency",
    "mas_conclusion_groundedness",
    "mas_pvi_mean",
    "mas_infogain_mean",
    "mas_inter_agent_coherence",
    "mas_information_flow",
]

COMPOSITE_METRICS = ["mas_combined_score", "mas_reasoning_quality_score"]

EXTRA_METRICS = [
    "mas_global_pvi",
    "mas_cognitive_depth",
    "mas_echo_chamber_score",
    "mas_claim_diversity",
]

ALL_SCORE_KEYS = PRIMARY_METRICS + COMPOSITE_METRICS + EXTRA_METRICS

AGENTS = ["Agent_Verifier", "Agent_Problem_Solver", "Agent_Code_Executor"]

AGENT_COMPONENTS = ["consistency", "compliance", "conclusion_groundedness"]


def _safe_col(code: str) -> str:
    return f"mast_{code.replace('.', '_')}"


def _load_json(path: Path):
    with open(path) as f:
        return json.load(f)


def build_trace_row(trace_id: int):
    folder = SCORED_DIR / f"mmlu_trace_{trace_id}"
    raw_path = RAW_DIR / f"mmlu_trace_{trace_id}.json"

    if not folder.is_dir():
        return None, None, f"mmlu_trace_{trace_id}"

    scores_path = folder / "artifact_scores.json"
    mas_scoring_path = folder / "artifact_mas_scoring.json"

    if not scores_path.exists():
        return None, None, f"mmlu_trace_{trace_id} (no artifact_scores.json)"

    scores_data = _load_json(scores_path)
    scores = scores_data.get("scores", {})
    mas_detail = scores_data.get("mas_detail", {})
    per_agent_weighted = mas_detail.get("per_agent_weighted", {})

    mas_scoring = _load_json(mas_scoring_path) if mas_scoring_path.exists() else {}

    row = {"trace_id": f"mmlu_trace_{trace_id}"}

    for key in ALL_SCORE_KEYS:
        val = scores.get(key)
        if key == "mas_conclusion_groundedness" and val is None:
            vals = [
                a.get("conclusion_groundedness")
                for a in per_agent_weighted.values()
                if a.get("conclusion_groundedness") is not None
            ]
            val = float(np.mean(vals)) if vals else None
        if key == "mas_echo_chamber_score" and val is None:
            ecs = mas_scoring.get("metrics", {}).get("echo_chamber_score", {})
            val = ecs.get("score") if isinstance(ecs, dict) else None
        row[key] = val

    raw = _load_json(raw_path) if raw_path.exists() else {}
    mast = raw.get("mast_annotation", {})
    active_codes = []
    for code in MAST_CODES:
        v = mast.get(code, 0)
        row[_safe_col(code)] = int(v)
        if v == 1:
            active_codes.append(code)

    row["mast_label_set"] = "|".join(sorted(active_codes)) if active_codes else "none"
    row["mast_label_count"] = len(active_codes)
    row["task_description"] = raw.get("task", {}).get("description", "")

    agent_rows = []
    weakest_agent = None
    weakest_agent_score = float("inf")
    weakest_component = None
    weakest_component_score = float("inf")
    weakest_component_agent = None

    for agent_name in AGENTS:
        agent_data = per_agent_weighted.get(agent_name, {})
        if not agent_data:
            continue

        ars = agent_data.get("reasoning_quality_score")
        if ars is None:
            ars = agent_data.get("weighted_score")

        a_row = {
            "trace_id": f"mmlu_trace_{trace_id}",
            "agent_name": agent_name,
            "agent_reasoning_score": ars,
            "alignment": agent_data.get("alignment"),
            "non_contradiction": agent_data.get("non_contradiction"),
        }

        for comp in AGENT_COMPONENTS:
            a_row[comp] = agent_data.get(comp)

        rqc = agent_data.get("reasoning_quality_components", {})
        a_row["rqs_pvi"] = rqc.get("pvi")
        a_row["rqs_infogain"] = rqc.get("infogain")
        a_row["rqs_groundedness"] = rqc.get("groundedness")
        a_row["rqs_consistency"] = rqc.get("consistency")

        agent_rows.append(a_row)

        score_val = ars if ars is not None else float("inf")
        if score_val < weakest_agent_score:
            weakest_agent_score = score_val
            weakest_agent = agent_name

        for comp in AGENT_COMPONENTS:
            cv = agent_data.get(comp)
            if cv is not None and cv < weakest_component_score:
                weakest_component_score = cv
                weakest_component = comp
                weakest_component_agent = agent_name

    row["weakest_agent"] = weakest_agent
    row["weakest_agent_score"] = weakest_agent_score if weakest_agent_score != float("inf") else None
    row["weakest_component"] = weakest_component
    row["weakest_component_score"] = weakest_component_score if weakest_component_score != float("inf") else None
    row["weakest_component_agent"] = weakest_component_agent

    return row, agent_rows, None


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    trace_rows = []
    agent_rows = []
    skipped = []

    for i in range(1, 101):
        t_row, a_rows, skip_reason = build_trace_row(i)
        if skip_reason:
            skipped.append(skip_reason)
            continue
        trace_rows.append(t_row)
        if a_rows:
            agent_rows.extend(a_rows)

    df_trace = pd.DataFrame(trace_rows)
    df_agent = pd.DataFrame(agent_rows)

    trace_path = OUT_DIR / "trace_level.csv"
    agent_path = OUT_DIR / "agent_level.csv"
    df_trace.to_csv(trace_path, index=False)
    df_agent.to_csv(agent_path, index=False)

    print(f"Processed: {len(trace_rows)} traces")
    print(f"Skipped:   {len(skipped)} — {skipped}")
    print(f"Agent rows: {len(agent_rows)}")
    print(f"Saved: {trace_path}")
    print(f"Saved: {agent_path}")

    missing = {}
    for col in ALL_SCORE_KEYS:
        n_null = df_trace[col].isna().sum()
        if n_null > 0:
            missing[col] = int(n_null)
    if missing:
        print(f"Missing values: {missing}")


if __name__ == "__main__":
    main()
