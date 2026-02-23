"""
MAS Evaluation Framework - Example Runner
=========================================

This is the main entry point for running MAS examples.

Usage:
    # Run default example
    python run_example.py
    
    # Run with custom query
    python run_example.py --query "I need a refund for order #123"
    
    # Run specific example
    python run_example.py --example call_center --query "Error 500 on login"
    
    # Custom trace output
    python run_example.py --trace-output traces/my_run.json
"""

import argparse
import sys
from pathlib import Path

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from tracing import setup_tracing, shutdown_tracing, get_exporter_by_index
from tracing.exporters import FileSpanExporter
from examples import run_example, EXAMPLE_REGISTRY
from examples.call_center.database import setup_database
from examples.call_center.registry import build_agents_registry, build_tools_registry, build_communication_graph


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run MAS examples with tracing for evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Billing query (routes to SQL)
  python run_example.py --query "My transaction #881 failed"
  
  # Technical query (routes to web search)  
  python run_example.py --query "Getting error 500 when logging in"
  
  # Custom session ID for trace grouping
  python run_example.py --session test-run-001
        """
    )
    
    parser.add_argument(
        "--example", "-e",
        default="call_center",
        choices=list(EXAMPLE_REGISTRY.keys()),
        help="Example to run (default: call_center)"
    )
    
    parser.add_argument(
        "--query", "-q",
        default="My transaction #881 failed, can you check the status?",
        help="User query to process"
    )
    
    parser.add_argument(
        "--session", "-s",
        default="eval-session-001",
        help="Session ID for trace grouping"
    )
    
    parser.add_argument(
        "--trace-output", "-t",
        default="traces/latest_trace.json",
        help="Path for trace JSON output"
    )
    
    parser.add_argument(
        "--no-trace",
        action="store_true",
        help="Disable tracing"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed output"
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    print("=" * 60)
    print("MAS Evaluation Framework - Example Runner")
    print("=" * 60)
    
    # Setup tracing
    if not args.no_trace:
        print(f"\n[1] Setting up tracing → {args.trace_output}")
        setup_tracing(
            service_name=f"mas-example-{args.example}",
            export_path=args.trace_output,
        )
    
    # Setup database for call_center example
    if args.example == "call_center":
        print("\n[2] Setting up database...")
        setup_database()
    
    # Run example
    print(f"\n[3] Running example: {args.example}")
    print(f"    Query: {args.query}")
    print(f"    Session: {args.session}")
    
    try:
        result = run_example(
            name=args.example,
            query=args.query,
            session_id=args.session,
        )
        
        print(f"\n[4] Route taken: {result['route_taken']}")
        print(f"\n[5] Final Response:")
        print("-" * 40)
        print(result['final_response'])
        print("-" * 40)
        
        # Build and inject registries into the trace
        if not args.no_trace:
            print("\n[5.5] Building agent & tool registries...")
            agents_registry = build_agents_registry(
                route_taken=result.get('route_taken'),
            )
            tools_registry = build_tools_registry(
                messages=result.get('messages', []),
            )
            communication_graph = build_communication_graph(
                route_taken=result.get('route_taken'),
            )
            
            # Inject into exporter
            exporter = get_exporter_by_index(0)
            if isinstance(exporter, FileSpanExporter):
                exporter.set_metadata(
                    agents_registry=agents_registry,
                    tools_registry=tools_registry,
                    communication_graph=communication_graph,
                )
                print(f"    → {agents_registry['total_agents']} agents registered")
                print(f"    → {tools_registry['total_tools']} tools registered")
                print(f"    → {communication_graph['total_edges']} communication edges mapped")
        
        if args.verbose:
            print("\n[Debug] Full message history:")
            for i, msg in enumerate(result['messages']):
                print(f"  [{i}] {type(msg).__name__}: {str(msg.content)[:100]}...")
        
    except ValueError as e:
        print(f"\n[ERROR] {e}")
        print("\nTo run this example, set your API key:")
        print("  set OPENROUTER_API_KEY=your-api-key  (Windows)")
        print("  export OPENROUTER_API_KEY=your-api-key  (Linux/Mac)")
        return 1
    
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1
    
    finally:
        # Shutdown tracing
        if not args.no_trace:
            print(f"\n[6] Trace exported to: {args.trace_output}")
            shutdown_tracing()
    
    print("\n" + "=" * 60)
    print("Done!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
