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
import importlib
import inspect
import sys
from datetime import datetime
from pathlib import Path

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from tracing import setup_tracing, shutdown_tracing, get_exporter_by_index
from tracing.exporters import FileSpanExporter
from examples import run_example, EXAMPLE_REGISTRY


def _get_primary_output(result: dict) -> str:
    """Select the best available final output field across examples."""
    for key in ("final_response", "final_consensus", "draft", "output"):
        value = result.get(key)
        if value:
            return str(value)
    return ""


def _print_execution_summary(result: dict) -> None:
    """Print a stable summary for different example result schemas."""
    route_taken = result.get("route_taken")
    if route_taken:
        print(f"\n[4] Route taken: {route_taken}")
    elif "rounds_completed" in result:
        print(f"\n[4] Rounds completed: {result.get('rounds_completed')}")
    else:
        print("\n[4] Route taken: n/a")

    print(f"\n[5] Final Response:")
    print("-" * 40)
    final_str = _get_primary_output(result)
    # Handle potential unicode print errors on Windows cmd
    print(final_str.encode("ascii", "replace").decode("ascii"))
    print("-" * 40)


def _invoke_registry_builder(registry_module, builder_name: str, result: dict):
    """Call a registry builder using only parameters it actually accepts."""
    if not hasattr(registry_module, builder_name):
        return None

    builder = getattr(registry_module, builder_name)
    signature = inspect.signature(builder)

    # Candidate inputs shared across examples. We pass only what the
    # specific builder declares in its signature.
    candidates = {
        "route_taken": result.get("route_taken"),
        "messages": result.get("messages", []),
        "agent_positions": result.get("agent_positions"),
        "final_consensus": result.get("final_consensus"),
        "final_response": result.get("final_response"),
        "session_id": result.get("session_id"),
        "query": result.get("query"),
    }

    kwargs = {}
    for param_name in signature.parameters:
        if param_name in result:
            kwargs[param_name] = result.get(param_name)
        elif param_name in candidates:
            kwargs[param_name] = candidates[param_name]

    return builder(**kwargs)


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
        default=None,
        help="Path for trace JSON output (default: traces/<example>_trace_<timestamp>.json)"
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

    parser.add_argument(
        "--enable-runtime-monitoring",
        action="store_true",
        help="Enable CPU/memory monitoring via psutil during execution"
    )

    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    # Generate timestamped trace path if not provided
    if args.trace_output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.trace_output = f"traces/{args.example}_trace_{timestamp}.json"
    
    print("=" * 60)
    print("MAS Evaluation Framework - Example Runner")
    print("=" * 60)
    
    # Setup tracing
    if not args.no_trace:
        print(f"\n[1] Setting up tracing -> {args.trace_output}")
        setup_tracing(
            service_name=f"mas-example-{args.example}",
            export_path=args.trace_output,
        )

    # Start runtime resource monitoring if requested
    resource_monitor = None
    if args.enable_runtime_monitoring:
        try:
            from core.resource_monitor import ResourceMonitor
            resource_monitor = ResourceMonitor(interval_ms=500)
            resource_monitor.start()
            print("    [Resource Monitor] Started (psutil-based CPU/memory sampling)")
        except Exception as e:
            print(f"    [Resource Monitor] Could not start: {e}")
            resource_monitor = None
    
    # Dynamically import the example's registry module
    try:
        registry_module = importlib.import_module(f"examples.{args.example}.registry")
    except ImportError as e:
        print(f"\n[WARNING] Could not import registry for '{args.example}': {e}")
        registry_module = None
    
    # Run any example-specific setup (e.g. database init)
    example_module = importlib.import_module(f"examples.{args.example}")
    if hasattr(example_module, "setup_database"):
        print("\n[2] Setting up database...")
        example_module.setup_database()
    else:
        print("\n[2] No database setup needed.")
    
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

        _print_execution_summary(result)
        
        # Build and inject registries into the trace (generic adapter)
        if not args.no_trace and registry_module is not None:
            print("\n[5.5] Building agent & tool registries...")

            agents_registry = _invoke_registry_builder(registry_module, "build_agents_registry", result)
            if agents_registry is None:
                agents_registry = {
                    "framework_name": args.example,
                    "total_agents": 0,
                    "agents": [],
                }

            tools_registry = _invoke_registry_builder(registry_module, "build_tools_registry", result)
            if tools_registry is None:
                tools_registry = {
                    "framework_name": args.example,
                    "total_tools": 0,
                    "tools": [],
                }

            communication_graph = _invoke_registry_builder(
                registry_module,
                "build_communication_graph",
                result,
            )
            
            # ── Update tool invocation counts from collected spans ──
            exporter = get_exporter_by_index(0)
            if isinstance(exporter, FileSpanExporter):
                tool_invocation_counts: dict[str, int] = {}
                for span_rec in exporter.get_spans():
                    tool_name = span_rec.openinference.tool_name
                    if tool_name:
                        tool_invocation_counts[tool_name] = tool_invocation_counts.get(tool_name, 0) + 1
                    # Also check attributes for tool.name
                    attr_tool = span_rec.attributes.get("tool.name")
                    if attr_tool and attr_tool != tool_name:
                        tool_invocation_counts[attr_tool] = tool_invocation_counts.get(attr_tool, 0) + 1

                if tool_invocation_counts:
                    for tool_entry in tools_registry.get("tools", []):
                        tname = tool_entry.get("tool_name", "")
                        count = tool_invocation_counts.get(tname, 0)
                        if count > 0:
                            tool_entry["invoked"] = True
                            tool_entry["invocation_count"] = count
                    print(f"    -> Tool invocation counts updated: {tool_invocation_counts}")

            # Inject into exporter
            exporter = get_exporter_by_index(0)
            if isinstance(exporter, FileSpanExporter):
                metadata = {
                    "agents_registry": agents_registry,
                    "tools_registry": tools_registry,
                }
                if communication_graph is not None:
                    metadata["communication_graph"] = communication_graph
                exporter.set_metadata(**metadata)
                print(f"    -> {agents_registry['total_agents']} agents registered")
                print(f"    -> {tools_registry['total_tools']} tools registered")
                if communication_graph:
                    print(f"    -> {communication_graph.get('total_edges', 0)} communication edges")

            # Inject resource monitoring data into trace metadata
            if resource_monitor is not None:
                monitor_samples = resource_monitor.stop()
                monitor_summary = resource_monitor.get_summary()
                exporter = get_exporter_by_index(0)
                if isinstance(exporter, FileSpanExporter):
                    exporter.set_metadata(resource_monitoring={
                        "samples": monitor_samples,
                        "summary": monitor_summary,
                    })
                    print(f"    -> Resource monitoring: {monitor_summary.get('sample_count', 0)} samples captured")
                resource_monitor = None
        
        if args.verbose:
            print("\n[Debug] Full message history:")
            for i, msg in enumerate(result.get("messages", [])):
                if hasattr(msg, "content"):
                    preview = str(msg.content)
                elif isinstance(msg, dict):
                    preview = str(msg.get("content", msg))
                else:
                    preview = str(msg)
                print(f"  [{i}] {type(msg).__name__}: {preview[:100]}...")
        
    except ValueError as e:
        print(f"\n[ERROR] {e}")
        print("\nPlease ensure your API key environment variable is set correctly.")
        print("For Google AI Studio: export GOOGLE_API_KEY=your-key")
        print("For OpenRouter: export OPENROUTER_API_KEY=your-key")
        return 1
    
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1
    
    finally:
        # Stop resource monitor if still running
        if resource_monitor is not None:
            try:
                resource_monitor.stop()
            except Exception:
                pass

        # Shutdown tracing
        if not args.no_trace:
            print(f"\n[6] Trace exported to: {args.trace_output}")
            shutdown_tracing()
    
    print("\n" + "=" * 60)
    print("Done!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
