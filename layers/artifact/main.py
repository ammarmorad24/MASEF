"""Artifact Layer runner with independently runnable steps."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if __package__ in (None, ""):
    ROOT = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(ROOT))

from layers import config
from layers.artifact import FactTableGenerator, ArtifactLayerParser
from layers.artifact.printer import print_summary
from layers.artifact.metrics import HallucinationMetric, RoscoeFactScorer
from layers.common import ensure_run_layout, infer_run_layout, update_run_manifest, write_json


ARTIFACT_STEPS = ("parse", "facts", "hallucination", "roscoe", "all")


def parse_artifact_trace(
    trace_file: str | Path,
    *,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    print_json: bool = False,
) -> dict:
    """Parse raw trace and produce the unified artifact_layer_traces.json.

    Combines structured analysis + full I/O + span linkage in one file.
    """
    trace_path = Path(trace_file)
    layout = ensure_run_layout(output_root=output_dir, trace_file=trace_path, run_id=run_id)

    # Parse with capture_all=True to get ALL interactions without length filtering
    parser = ArtifactLayerParser(capture_all=True)
    result = parser.parse_file(trace_path)

    # Build unified traces output with cross_link_index
    cross_link_index = {}
    sessions_data = []

    for session in result.sessions:
        session_interactions = []
        for interaction in session.interactions:
            interaction_dict = {
                "step": interaction.step,
                "interaction_type": interaction.interaction_type,
                "source": interaction.source,
                "input_text": interaction.input_text,
                "output_text": interaction.output_text,
            }
            if interaction.span_id:
                interaction_dict["span_id"] = interaction.span_id
                cross_link_index[interaction.span_id] = {
                    "type": interaction.interaction_type,
                    "source": interaction.source,
                    "step": interaction.step,
                }
            if interaction.parent_span_id:
                interaction_dict["parent_span_id"] = interaction.parent_span_id
            session_interactions.append(interaction_dict)

        sessions_data.append({
            "session_id": session.session_id,
            "trace_id": session.trace_id,
            "input_query": session.input_query,
            "final_output": session.final_output,
            "interactions": session_interactions,
            "total_interactions": len(session_interactions),
            "tool_interactions": sum(1 for i in session_interactions if i["interaction_type"] == "tool_call"),
            "agent_interactions": sum(1 for i in session_interactions if i["interaction_type"] == "agent_response"),
        })

    traces_data = {
        "layer": "artifact",
        "framework_name": result.framework_name,
        "export_time": result.export_time,
        "trace_format": result.trace_format,
        "total_sessions": len(sessions_data),
        "total_interactions": sum(s["total_interactions"] for s in sessions_data),
        "total_tool_interactions": sum(s["tool_interactions"] for s in sessions_data),
        "total_agent_interactions": sum(s["agent_interactions"] for s in sessions_data),
        "cross_link_index": cross_link_index,
        "sessions": sessions_data,
    }

    write_json(layout.artifact_layer_traces_path, traces_data)
    print(f"[OK] Artifact layer traces written to {layout.artifact_layer_traces_path}")

    update_run_manifest(layout, trace_file=trace_path, selected_layers=["artifact"])

    if print_json:
        print(json.dumps(traces_data, indent=2))
    else:
        print_summary(result)

    return {
        "run_id": layout.example_name,
        "layout": layout,
        "output_path": str(layout.artifact_layer_traces_path),
        "result": traces_data,
    }


def generate_fact_table(
    trace_file: str | Path,
    *,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    model: str | None = None,
) -> dict:
    trace_path = Path(trace_file)

    if (
        trace_path.name == "artifact_layer_traces.json"
        and output_dir is None
        and run_id is None
        and trace_path.parent.parent.exists()
    ):
        # Keep outputs colocated with the provided artifact traces by default.
        layout = ensure_run_layout(
            output_root=trace_path.parent.parent,
            run_id=trace_path.parent.name,
        )
    else:
        layout = ensure_run_layout(output_root=output_dir, trace_file=trace_path, run_id=run_id)

    print("=" * 60)
    print("  FACT TABLE GENERATION")
    print("=" * 60)
    print(f"  Trace  : {trace_path}")
    print(f"  Output : {layout.fact_table_path}")

    # Ensure artifact_layer_traces.json exists for the fact extractor
    if not layout.artifact_layer_traces_path.exists():
        print("  Generating artifact_layer_traces.json first...")
        parse_artifact_trace(trace_path, output_dir=output_dir, run_id=run_id)

    generator = FactTableGenerator(model=model)
    fact_table = generator.generate_fact_table(str(trace_path), str(layout.fact_table_path))

    update_run_manifest(layout, trace_file=trace_path, selected_layers=["artifact"])

    summary = fact_table.get("summary", {})
    print(f"\n  [OK] Fact table generated -> {layout.fact_table_path}")
    print(f"     Total facts       : {summary.get('total_facts', 0)}")
    print(f"     Tool facts (GT)   : {summary.get('tool_facts_count', 0)}")
    print(f"     Agent facts       : {summary.get('agent_facts_count', 0)}")
    print("=" * 60)

    return {
        "run_id": layout.example_name,
        "layout": layout,
        "fact_table": fact_table,
        "fact_table_path": str(layout.fact_table_path),
    }


def run_artifact_metrics(
    fact_table_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    roscoe_groups: list[str] | None = None,
    mas_roscoe_groups: list[str] | None = None,
    run_hallucination: bool = True,
    run_roscoe: bool = True,
) -> dict:
    layout = infer_run_layout(fact_table_path, output_root=output_dir, run_id=run_id)
    roscoe_groups = roscoe_groups or ["semantic", "inference", "language"]

    print("=" * 60)
    print("  ARTIFACT-LAYER EVALUATION")
    print("=" * 60)
    print(f"  Fact table : {fact_table_path}")
    print(f"  Output     : {layout.example_dir}")
    print(f"  ROSCOE     : {', '.join(roscoe_groups)}")
    if mas_roscoe_groups:
        print(f"  MAS ROSCOE : {', '.join(mas_roscoe_groups)}")

    results = {
        "run_id": layout.example_name,
        "fact_table_path": str(fact_table_path),
        "hallucination_analysis": None,
        "roscoe_scores": None,
        "analysis_path": str(layout.hallucination_path),
        "roscoe_path": str(layout.roscoe_path),
    }

    # Locate agent/tool layer results from the run directory
    agent_layer_path = None
    tool_layer_path = None
    if layout.example_dir.exists():
        candidate_agent = layout.example_dir / "agents_layer_traces.json"
        candidate_tool = layout.example_dir / "tools_layer_traces.json"
        if candidate_agent.exists():
            agent_layer_path = str(candidate_agent)
            print(f"  Agent layer: {agent_layer_path}")
        if candidate_tool.exists():
            tool_layer_path = str(candidate_tool)
            print(f"  Tool layer : {tool_layer_path}")

    if run_hallucination:
        print("\n" + "-" * 50)
        print("  STEP 1 / 2 : Hallucination Analysis")
        print("-" * 50)
        try:
            metric = HallucinationMetric()
            analysis = metric.analyze(str(fact_table_path), str(layout.hallucination_path))
            metric.print_report(analysis)
            results["hallucination_analysis"] = analysis
        except ImportError as error:
            print("\n[WARN] Missing dependency: pip install sentence-transformers scikit-learn")
            print(f"  ({error})")
        except Exception as error:
            print(f"\n[ERROR] Hallucination analysis failed: {error}")

    if run_roscoe:
        print("\n" + "-" * 50)
        print("  STEP 2 / 2 : ROSCOE Reasoning Scores")
        print("-" * 50)
        try:
            scorer = RoscoeFactScorer(score_groups=roscoe_groups)
            roscoe_result = scorer.score_fact_table(
                str(fact_table_path),
                str(layout.roscoe_path),
                agent_layer_path=agent_layer_path,
                tool_layer_path=tool_layer_path,
                mas_score_groups=mas_roscoe_groups,
            )
            scorer.print_report(roscoe_result)
            results["roscoe_scores"] = roscoe_result
        except ImportError as error:
            print("\n[WARN] Missing dependency: pip install sentence-transformers transformers torch")
            print(f"  ({error})")
        except Exception as error:
            print(f"\n[ERROR] ROSCOE scoring failed: {error}")

    update_run_manifest(layout, selected_layers=["artifact"])
    return results


def run_artifact_layer(
    *,
    step: str,
    trace_file: str | Path | None = None,
    fact_table_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    run_id: str | None = None,
    model: str | None = None,
    roscoe_groups: list[str] | None = None,
    mas_roscoe_groups: list[str] | None = None,
    print_json: bool = False,
) -> dict:
    if step not in ARTIFACT_STEPS:
        raise ValueError(f"Unsupported artifact step: {step}")

    if step == "parse":
        if not trace_file:
            raise ValueError("Artifact parse requires a trace file.")
        return parse_artifact_trace(
            trace_file, output_dir=output_dir, run_id=run_id, print_json=print_json,
        )

    if step in {"facts", "all"}:
        if not trace_file:
            raise ValueError("Artifact facts/all requires a trace file.")
        fact_result = generate_fact_table(trace_file, output_dir=output_dir, run_id=run_id, model=model)
        if step == "facts":
            return fact_result
        fact_table_path = fact_result["fact_table_path"]
        run_id = fact_result["run_id"]

    if not fact_table_path:
        raise ValueError("Artifact hallucination/roscoe requires a fact table path.")

    if step == "hallucination":
        return run_artifact_metrics(
            fact_table_path,
            output_dir=output_dir,
            run_id=run_id,
            roscoe_groups=roscoe_groups,
            mas_roscoe_groups=mas_roscoe_groups,
            run_hallucination=True,
            run_roscoe=False,
        )
    if step == "roscoe":
        return run_artifact_metrics(
            fact_table_path,
            output_dir=output_dir,
            run_id=run_id,
            roscoe_groups=roscoe_groups,
            mas_roscoe_groups=mas_roscoe_groups,
            run_hallucination=False,
            run_roscoe=True,
        )
    return run_artifact_metrics(
        fact_table_path,
        output_dir=output_dir,
        run_id=run_id,
        roscoe_groups=roscoe_groups,
        mas_roscoe_groups=mas_roscoe_groups,
        run_hallucination=True,
        run_roscoe=True,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Artifact Layer steps.")
    parser.add_argument("step", nargs="?", default="all", choices=ARTIFACT_STEPS)
    parser.add_argument("-t", "--trace", dest="trace_file", help="Trace JSON path.")
    parser.add_argument("-f", "--fact-table", help="Existing fact table JSON path.")
    parser.add_argument("-o", "--output-dir", default=config.DEFAULT_OUTPUT_DIR, help="Output root directory.")
    parser.add_argument("--run-id", default=None, help="Reuse or force a specific run directory name.")
    parser.add_argument(
        "--roscoe-groups",
        nargs="+",
        default=["semantic", "inference", "language"],
        choices=["semantic", "inference", "language"],
        help="ROSCOE score groups.",
    )
    parser.add_argument(
        "--mas-roscoe",
        action="store_true",
        default=False,
        help="Enable MAS ROSCOE multi-agent collective thought scoring.",
    )
    parser.add_argument("-m", "--model", default=None, help="LLM model for fact extraction.")
    parser.add_argument("--json", action="store_true", help="Also print the JSON to stdout.")
    args = parser.parse_args(argv)

    if args.step in {"parse", "facts", "all"} and not args.trace_file:
        parser.error("parse/facts/all requires --trace")
    if args.step in {"hallucination", "roscoe"} and not args.fact_table:
        parser.error("hallucination/roscoe requires --fact-table")
    if args.trace_file and not os.path.exists(args.trace_file):
        parser.error(f"Trace file not found: {args.trace_file}")
    if args.fact_table and not os.path.exists(args.fact_table):
        parser.error(f"Fact table not found: {args.fact_table}")

    # MAS ROSCOE groups (all groups when flag is enabled)
    mas_groups = ["mas_paf", "mas_cac", "mas_pq", "mas_cd"] if args.mas_roscoe else None

    run_artifact_layer(
        step=args.step,
        trace_file=args.trace_file,
        fact_table_path=args.fact_table,
        output_dir=args.output_dir,
        run_id=args.run_id,
        model=args.model,
        roscoe_groups=args.roscoe_groups,
        mas_roscoe_groups=mas_groups,
        print_json=args.json,
    )


if __name__ == "__main__":
    main()