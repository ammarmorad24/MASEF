#!/usr/bin/env python
"""
MAS Evaluation Runner
=====================

Two modes, controlled via CLI flags:

  MODE 1 – FACTS ONLY  (--facts-only)
    Generate the fact table from a raw trace. No evaluation.
    python run_evaluation.py --facts-only -t traces/latest_trace.json

  MODE 2 – EVALUATE  (default, or --evaluate)
    Run hallucination analysis + ROSCOE scoring on an *existing* fact table.
    python run_evaluation.py --evaluate -f evaluation_output/fact_table_xxx.json

  You can also do BOTH in one shot (no mode flag):
    python run_evaluation.py -t traces/latest_trace.json
    This generates the fact table, then immediately evaluates it.
"""

import argparse
import os
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from layers import config
from layers.artifact import FactTableGenerator, HallucinationMetric, RoscoeFactScorer


# ================================================================== #
#  Step runners
# ================================================================== #

def generate_fact_table(
    trace_file: str,
    output_dir: str,
    model: str = None,
) -> dict:
    """
    STEP 1 – Extract facts from a trace file using the LLM.

    Returns:
        dict with 'fact_table' data and 'fact_table_path'.
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fact_table_path = os.path.join(output_dir, f"fact_table_{timestamp}.json")

    print("=" * 60)
    print("  FACT TABLE GENERATION")
    print("=" * 60)
    print(f"  Trace  : {trace_file}")
    print(f"  Output : {fact_table_path}")

    generator = FactTableGenerator(model=model)
    fact_table = generator.generate_fact_table(trace_file, fact_table_path)

    summary = fact_table.get("summary", {})
    print(f"\n  [OK] Fact table generated -> {fact_table_path}")
    print(f"     Total facts       : {summary.get('total_facts', 0)}")
    print(f"     Tool facts (GT)   : {summary.get('tool_facts_count', 0)}")
    print(f"     Agent facts       : {summary.get('agent_facts_count', 0)}")
    print("=" * 60)

    return {"fact_table": fact_table, "fact_table_path": fact_table_path}


def run_evaluation(
    fact_table_path: str,
    output_dir: str,
    roscoe_groups: list = None,
) -> dict:
    """
    STEP 2+3 – Hallucination analysis + ROSCOE scoring on an existing fact table.

    Returns:
        dict with hallucination_analysis and roscoe_scores.
    """
    os.makedirs(output_dir, exist_ok=True)
    roscoe_groups = roscoe_groups or ["semantic", "inference", "language"]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    analysis_path = os.path.join(output_dir, f"hallucination_analysis_{timestamp}.json")
    roscoe_path   = os.path.join(output_dir, f"roscoe_scores_{timestamp}.json")

    print("=" * 60)
    print("  ARTIFACT-LAYER EVALUATION")
    print("=" * 60)
    print(f"  Fact table : {fact_table_path}")
    print(f"  Output     : {output_dir}")
    print(f"  ROSCOE     : {', '.join(roscoe_groups)}")

    results = {
        "fact_table_path": fact_table_path,
        "hallucination_analysis": None,
        "roscoe_scores": None,
    }

    # ---- Hallucination Analysis ---- #
    print("\n" + "-" * 50)
    print("  STEP 1 / 2 : Hallucination Analysis")
    print("-" * 50)

    try:
        metric = HallucinationMetric()
        analysis = metric.analyze(fact_table_path, analysis_path)
        metric.print_report(analysis)
        results["hallucination_analysis"] = analysis
        results["analysis_path"] = analysis_path
    except ImportError as e:
        print(f"\n[WARN] Missing dependency: pip install sentence-transformers scikit-learn")
        print(f"  ({e})")
    except Exception as e:
        print(f"\n[ERROR] Hallucination analysis failed: {e}")

    # ---- ROSCOE Reasoning Scores ---- #
    print("\n" + "-" * 50)
    print("  STEP 2 / 2 : ROSCOE Reasoning Scores")
    print("-" * 50)

    try:
        scorer = RoscoeFactScorer(score_groups=roscoe_groups)
        roscoe_result = scorer.score_fact_table(fact_table_path, roscoe_path)
        scorer.print_report(roscoe_result)
        results["roscoe_scores"] = roscoe_result
        results["roscoe_path"] = roscoe_path
    except ImportError as e:
        print(f"\n[WARN] Missing dependency: pip install sentence-transformers transformers torch")
        print(f"  ({e})")
    except Exception as e:
        print(f"\n[ERROR] ROSCOE scoring failed: {e}")

    # ---- Summary ---- #
    print_eval_summary(results)
    return results


def print_eval_summary(results: dict):
    """Print evaluation summary."""
    print("\n" + "=" * 60)
    print("  EVALUATION COMPLETE")
    print("=" * 60)

    if results.get("hallucination_analysis"):
        h = results["hallucination_analysis"].get("summary", {})
        print(f"\n  [Hallucination] -> {results.get('analysis_path', 'N/A')}")
        print(f"     Groundedness      : {h.get('groundedness_score', 0):.2%}")
        print(f"     Hallucination rate: {h.get('hallucination_rate', 0):.2%}")
        print(f"     Grounded          : {h.get('grounded_facts', 0)}")
        print(f"     Ungrounded        : {h.get('ungrounded_facts', 0)}")
    else:
        print("\n  [Hallucination] -> failed (see warnings above)")

    if results.get("roscoe_scores"):
        scores = results["roscoe_scores"].get("scores", {})
        print(f"\n  [ROSCOE] -> {results.get('roscoe_path', 'N/A')}")
        for name, value in scores.items():
            print(f"     {name:<30s}: {value:.4f}")
    else:
        print("\n  [ROSCOE] -> failed (see warnings above)")

    print("\n" + "=" * 60)


# ================================================================== #
#  CLI
# ================================================================== #

def main():
    parser = argparse.ArgumentParser(
        description="MASEF Artifact-Layer: fact extraction & evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  --facts-only   Generate fact table from a trace (no evaluation)
  --evaluate     Run evaluation on an existing fact table
  (neither)      Full pipeline: generate facts then evaluate

Examples:
  # 1) Extract facts only
  python run_evaluation.py --facts-only -t traces/latest_trace.json

  # 2) Evaluate an existing fact table
  python run_evaluation.py --evaluate -f evaluation_output/fact_table_xxx.json

  # 3) Full pipeline (facts + evaluation in one shot)
  python run_evaluation.py -t traces/latest_trace.json

  # 4) Full pipeline with all ROSCOE groups
  python run_evaluation.py -t traces/latest_trace.json --roscoe-groups semantic inference language
        """,
    )

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--facts-only",
        action="store_true",
        help="Only generate the fact table from a trace (no evaluation).",
    )
    mode.add_argument(
        "--evaluate",
        action="store_true",
        help="Only run evaluation (hallucination + ROSCOE) on an existing fact table.",
    )

    parser.add_argument(
        "-t", "--trace-file",
        help="Path to trace JSON file (required for --facts-only or full pipeline).",
    )
    parser.add_argument(
        "-f", "--fact-table",
        help="Path to an existing fact table JSON (required for --evaluate).",
    )
    parser.add_argument(
        "-o", "--output-dir",
        default=config.DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {config.DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--roscoe-groups",
        nargs="+",
        default=["semantic", "inference", "language"],
        choices=["semantic", "inference", "language"],
        help="ROSCOE score groups (default: all three).",
    )
    parser.add_argument(
        "-k", "--api-key",
        help="OpenRouter API key (or set OPENROUTER_API_KEY env var).",
    )
    parser.add_argument(
        "-m", "--model",
        default=None,
        help=f"LLM model for fact extraction (default: {config.FACT_LLM_MODEL}).",
    )

    args = parser.parse_args()

    # -------------------------------------------------------------- #
    #  Mode: --facts-only
    # -------------------------------------------------------------- #
    if args.facts_only:
        if not args.trace_file:
            parser.error("--facts-only requires -t / --trace-file")
        if not os.path.exists(args.trace_file):
            print(f"Error: Trace file not found: {args.trace_file}")
            sys.exit(1)
        generate_fact_table(args.trace_file, args.output_dir, model=args.model)
        return

    # -------------------------------------------------------------- #
    #  Mode: --evaluate  (on existing fact table)
    # -------------------------------------------------------------- #
    if args.evaluate:
        if not args.fact_table:
            parser.error("--evaluate requires -f / --fact-table")
        if not os.path.exists(args.fact_table):
            print(f"Error: Fact table not found: {args.fact_table}")
            sys.exit(1)
        run_evaluation(args.fact_table, args.output_dir, roscoe_groups=args.roscoe_groups)
        return

    # -------------------------------------------------------------- #
    #  Default: full pipeline  (facts → evaluate)
    # -------------------------------------------------------------- #
    if not args.trace_file:
        parser.error("Provide -t / --trace-file for the full pipeline, "
                      "or use --facts-only / --evaluate for individual steps.")
    if not os.path.exists(args.trace_file):
        print(f"Error: Trace file not found: {args.trace_file}")
        sys.exit(1)

    # Step 1: generate fact table
    ft_result = generate_fact_table(args.trace_file, args.output_dir, model=args.model)

    # Step 2+3: evaluate it
    print()  # blank line between the two stages
    run_evaluation(ft_result["fact_table_path"], args.output_dir, roscoe_groups=args.roscoe_groups)


if __name__ == "__main__":
    main()
