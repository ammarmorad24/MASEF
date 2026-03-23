"""
Data Analysis Team Demo
========================
Demonstrates the multi-agent data analysis system with bug injection.

Usage:
    python demo.py [--query "your analysis query"] [--dataset path/to/data.csv] [--seed N]
"""

import argparse
import random
import sys
import json
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from examples.data_analysis import run, setup_database, get_bug_injector
from examples.data_analysis.agents import load_example_dataset
from examples.data_analysis.bug_injector import BugInjector

def main():
    parser = argparse.ArgumentParser(
        description="Run data analysis team with bug injection demo"
    )
    parser.add_argument(
        "--query",
        type=str,
        default="Analyze the sales data to find total revenue by product category and identify top-performing products.",
        help="Analysis query to process"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path to dataset CSV (uses default sales_data.csv if not provided)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible bug injection (default: 42)"
    )
    parser.add_argument(
        "--bug-prob",
        type=float,
        default=0.3,
        help="Bug injection probability (default: 0.3)"
    )
    parser.add_argument(
        "--no-bugs",
        action="store_true",
        help="Disable bug injection for clean run"
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Display communication graph (requires graphviz)"
    )

    args = parser.parse_args()

    # Set random seed
    random.seed(args.seed)

    print("=" * 70)
    print("DATA ANALYSIS TEAM DEMO")
    print("=" * 70)
    print(f"\nQuery: {args.query}")
    print(f"Bug probability: {'DISABLED' if args.no_bugs else args.bug_prob}")
    print(f"Random seed: {args.seed}")
    print()

    # Initialize database
    print("[Setup] Initializing database...")
    setup_database()

    # Load dataset
    print("[Setup] Loading dataset...")
    if args.dataset:
        load_example_dataset()  # This will load the specified dataset
    else:
        load_example_dataset()
    print()

    # Configure bug injector
    if not args.no_bugs:
        injector = BugInjector(injection_probability=args.bug_prob)
        from examples.data_analysis.tools import set_bug_injector
        set_bug_injector(injector)
        print(f"[Config] Bug injector active with probability {args.bug_prob}")
    else:
        injector = BugInjector(injection_probability=0.0)
        from examples.data_analysis.tools import set_bug_injector
        set_bug_injector(injector)
        print("[Config] Bug injection DISABLED")
    print()

    # Run analysis
    print("=" * 70)
    print("RUNNING ANALYSIS")
    print("=" * 70)
    print()

    try:
        result = run(
            query=args.query,
            session_id=f"demo-{args.seed}",
            dataset_path=args.dataset
        )

        # Display results
        print()
        print("=" * 70)
        print("RESULTS")
        print("=" * 70)
        print()

        # Execution status
        status_icon = "✓" if result['execution_success'] else "✗"
        print(f"{status_icon} Execution: {'SUCCESS' if result['execution_success'] else 'FAILED'}")

        # Bug injection status
        if result['bug_injected']:
            print(f"⚠️  Bug Injected:")
            print(f"   Type: {result['bug_type']}")
            if result['bug_details']:
                print(f"   Details: {json.dumps(result['bug_details'], indent=6, default=str)}")
        else:
            print("✓ No bugs injected")

        print()
        print("-" * 70)
        print("FINAL REPORT:")
        print("-" * 70)
        print(result['final_report'])
        print()

        print("-" * 70)
        print("GENERATED CODE:")
        print("-" * 70)
        print(result['generated_code'])
        print()

        print("-" * 70)
        print("INSIGHTS:")
        print("-" * 70)
        for insight in result['insights']:
            print(f"  • {insight}")
        print()

        print("=" * 70)
        print("ROUTE TAKEN:")
        print("=" * 70)
        print(f"Execution path: {result['route_taken']}")
        print()

        # Save detailed results to JSON
        output_file = f"analysis_result_seed{args.seed}.json"
        serializable_result = {
            'query': result.get('final_report', ''),
            'final_report': result.get('final_report', ''),
            'execution_success': result.get('execution_success', False),
            'bug_injected': result.get('bug_injected', False),
            'bug_type': result.get('bug_type'),
            'bug_details': result.get('bug_details', {}),
            'generated_code': result.get('generated_code', ''),
            'execution_result': result.get('execution_result', ''),
            'insights': result.get('insights', []),
            'route_taken': result.get('route_taken', ''),
            'plan': result.get('plan', {}),
        }

        with open(output_file, 'w') as f:
            json.dump(serializable_result, f, indent=2, default=str)

        print(f"[Saved] Detailed results saved to: {output_file}")
        print()

        # Optionally visualize graph
        if args.visualize:
            try:
                from examples.data_analysis.registry import build_communication_graph
                graph = build_communication_graph(result.get('route_taken'))

                print("=" * 70)
                print("COMMUNICATION GRAPH:")
                print("=" * 70)
                print(f"Entry point: {graph['entry_point']}")
                print(f"Terminal agents: {graph['terminal_agents']}")
                print(f"Total edges: {graph['total_edges']}")
                print("\nEdges traversed:")
                for edge in graph['edges']:
                    status = "✓" if edge['traversed'] else "○"
                    print(f"  {status} {edge['source']} → {edge['target']} ({edge['edge_type']})")
                print()
            except ImportError:
                print("[Warning] graphviz not installed, skipping visualization")
                print("         pip install graphviz to enable visualization")

    except Exception as e:
        print(f"[ERROR] Analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0

if __name__ == "__main__":
    sys.exit(main())
