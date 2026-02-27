#!/usr/bin/env python
"""
MAS Evaluation Runner
=====================

Main entry point for running evaluation on MAS traces.
Generates fact tables using OpenIE, builds knowledge graphs,
and performs hallucination analysis.

Usage:
    python run_evaluation.py -t traces/latest_trace.json
    python run_evaluation.py -t traces/latest_trace.json --skip-hallucination
    python run_evaluation.py -t traces/latest_trace.json --skip-kg
    python run_evaluation.py -t "layers idea demo/test_trace.json" -o results/
"""

import argparse
import os
import sys
from pathlib import Path
from datetime import datetime

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from layers import config
from layers.artifact import FactTableGenerator, HallucinationMetric
from layers.artifact.knowledge_graph import build_knowledge_graph, print_kg_report


def run_evaluation(
    trace_file: str,
    output_dir: str = None,
    skip_hallucination: bool = False,
    skip_kg: bool = False,
) -> dict:
    """
    Run full evaluation pipeline on a trace file.

    Args:
        trace_file: Path to trace JSON file
        output_dir: Output directory for results
        skip_hallucination: Skip hallucination analysis (just generate fact table)
        skip_kg: Skip knowledge graph construction

    Returns:
        Dictionary containing evaluation results
    """
    # Setup output directory
    output_dir = output_dir or config.DEFAULT_OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fact_table_path = os.path.join(output_dir, f"fact_table_{timestamp}.json")
    kg_path = os.path.join(output_dir, f"knowledge_graph_{timestamp}.json")
    analysis_path = os.path.join(output_dir, f"hallucination_analysis_{timestamp}.json")

    print("="*60)
    print("MAS EVALUATION PIPELINE")
    print("="*60)
    print(f"\nInput trace: {trace_file}")
    print(f"Output directory: {output_dir}")

    # Step 1: Generate fact table
    print("\n" + "-"*40)
    print("STEP 1: Generating Fact Table (OpenIE)")
    print("-"*40)

    generator = FactTableGenerator()

    try:
        fact_table = generator.generate_fact_table(trace_file, fact_table_path)
    except Exception as e:
        print(f"\n[ERROR] Error generating fact table: {e}")
        return {"error": str(e)}

    results = {
        "trace_file": trace_file,
        "fact_table_path": fact_table_path,
        "fact_table": fact_table,
        "knowledge_graph": None,
        "hallucination_analysis": None
    }

    # Step 1.5: Knowledge Graph Construction
    if not skip_kg and config.KG_ENABLED:
        print("\n" + "-"*40)
        print("STEP 1.5: Knowledge Graph Construction")
        print("-"*40)

        try:
            kg_report = build_knowledge_graph(trace_file, kg_path)
            print_kg_report(kg_report)
            results["knowledge_graph"] = kg_report
            results["kg_path"] = kg_path
        except Exception as e:
            print(f"\n[WARN] Knowledge graph construction failed: {e}")
            print("  The pipeline will continue with hallucination analysis.")
    elif skip_kg:
        print("\n[OK] Skipping knowledge graph construction (--skip-kg)")

    if skip_hallucination:
        print("\n[OK] Skipping hallucination analysis (--skip-hallucination)")
        print_summary(results)
        return results

    # Step 2: Hallucination analysis
    print("\n" + "-"*40)
    print("STEP 2: Hallucination Analysis")
    print("-"*40)

    try:
        metric = HallucinationMetric()
        analysis = metric.analyze(fact_table_path, analysis_path)
        metric.print_report(analysis)
        results["hallucination_analysis"] = analysis
        results["analysis_path"] = analysis_path
    except ImportError as e:
        print(f"\n[WARN] Hallucination analysis requires additional dependencies:")
        print(f"  pip install sentence-transformers scikit-learn")
        print(f"\nError: {e}")
    except Exception as e:
        print(f"\n[ERROR] Error during hallucination analysis: {e}")

    print_summary(results)
    return results


def print_summary(results: dict):
    """Print a summary of the evaluation results."""
    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)

    if "error" in results:
        print(f"\n[FAILED] Evaluation failed: {results['error']}")
        return

    fact_table = results.get("fact_table", {})
    summary = fact_table.get("summary", {})

    print(f"\n[FACTS] Fact Table: {results.get('fact_table_path', 'N/A')}")
    print(f"   - Total facts: {summary.get('total_facts', 0)}")
    print(f"   - Tool facts (ground truth): {summary.get('tool_facts_count', 0)}")
    print(f"   - Agent facts (to verify): {summary.get('agent_facts_count', 0)}")

    if results.get("knowledge_graph"):
        kg = results["knowledge_graph"]
        kg_summary = kg.get("knowledge_graph", {}).get("summary", {})

        print(f"\n[KG] Knowledge Graph: {results.get('kg_path', 'N/A')}")
        print(f"   - Triplets: {kg_summary.get('total_triplets', 0)}")
        print(f"   - Nodes: {kg_summary.get('total_nodes', 0)}")
        print(f"   - Contradictions: {kg_summary.get('total_contradictions', 0)}")

    if results.get("hallucination_analysis"):
        analysis = results["hallucination_analysis"]
        h_summary = analysis.get("summary", {})

        print(f"\n[ANALYSIS] Hallucination Analysis: {results.get('analysis_path', 'N/A')}")
        print(f"   - Groundedness score: {h_summary.get('groundedness_score', 0):.2%}")
        print(f"   - Hallucination rate: {h_summary.get('hallucination_rate', 0):.2%}")
        print(f"   - Grounded facts: {h_summary.get('grounded_facts', 0)}")
        print(f"   - Ungrounded facts: {h_summary.get('ungrounded_facts', 0)}")

    print("\n" + "="*60)


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description='Run evaluation on MAS trace files',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_evaluation.py -t traces/latest_trace.json
  python run_evaluation.py -t traces/latest_trace.json --skip-hallucination
  python run_evaluation.py -t "layers idea demo/test_trace.json" -o results/
        """
    )

    parser.add_argument(
        '-t', '--trace-file',
        default='traces/latest_trace.json',
        help='Path to trace JSON file (default: traces/latest_trace.json)'
    )
    parser.add_argument(
        '-o', '--output-dir',
        default=None,
        help=f'Output directory for results (default: {config.DEFAULT_OUTPUT_DIR})'
    )
    parser.add_argument(
        '--skip-hallucination',
        action='store_true',
        help='Skip hallucination analysis (just generate fact table)'
    )
    parser.add_argument(
        '--skip-kg',
        action='store_true',
        help='Skip knowledge graph construction'
    )

    args = parser.parse_args()

    # Validate trace file exists
    if not os.path.exists(args.trace_file):
        print(f"Error: Trace file not found: {args.trace_file}")
        sys.exit(1)

    run_evaluation(
        trace_file=args.trace_file,
        output_dir=args.output_dir,
        skip_hallucination=args.skip_hallucination,
        skip_kg=args.skip_kg,
    )


if __name__ == '__main__':
    main()
