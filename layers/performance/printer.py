"""Console summary printer for the Performance & Resource Evaluation Layer."""

from __future__ import annotations

from typing import Any


def print_summary(result: dict[str, Any]) -> None:
    """Print a human-readable summary of the performance layer extraction."""
    print("\n" + "=" * 60)
    print("  PERFORMANCE LAYER — EXTRACTION SUMMARY")
    print("=" * 60)

    framework = result.get("framework_name", "unknown")
    sessions = result.get("sessions", [])
    total_dur = result.get("total_duration_ms", 0.0)

    print(f"\n  Framework:    {framework}")
    print(f"  Sessions:     {len(sessions)}")
    print(f"  Total Duration: {total_dur / 1000:.2f}s")

    for session in sessions:
        sid = session.get("session_id", "unknown")
        dur = session.get("total_duration_ms", 0.0)
        agents = session.get("agent_performances", {})
        tools = session.get("tool_performances", {})

        print(f"\n  ── Session: {sid} ──")
        print(f"     Duration:       {dur / 1000:.2f}s")
        print(f"     Agents:         {len(agents)}")
        print(f"     Tools:          {len(tools)}")
        print(f"     LLM Calls:     {session.get('total_llm_calls', 0)}")
        print(f"     Tool Calls:     {session.get('total_tool_calls', 0)}")
        print(f"     Total Tokens:   {session.get('total_tokens_total', 0):,}")
        print(f"     Prompt Tokens:  {session.get('total_tokens_prompt', 0):,}")
        print(f"     Compl. Tokens:  {session.get('total_tokens_completion', 0):,}")

        if agents:
            print(f"\n     Per-Agent Performance:")
            print(f"     {'Agent':<20} {'Duration':>10} {'LLM Calls':>10} {'Tokens':>10}")
            print(f"     {'─' * 20} {'─' * 10} {'─' * 10} {'─' * 10}")
            for name, perf in agents.items():
                dur_str = f"{(perf.get('total_duration_ms') or 0) / 1000:.2f}s"
                llm = perf.get("llm_calls", 0)
                tokens = perf.get("total_tokens_total", 0) or 0
                print(f"     {name:<20} {dur_str:>10} {llm:>10} {tokens:>10,}")

        if tools:
            print(f"\n     Per-Tool Performance:")
            print(f"     {'Tool':<20} {'Calls':>8} {'Avg (ms)':>10} {'Success':>8}")
            print(f"     {'─' * 20} {'─' * 8} {'─' * 10} {'─' * 8}")
            for name, perf in tools.items():
                calls = perf.get("invocations", 0)
                avg = f"{perf.get('avg_duration_ms') or 0:.1f}"
                success = perf.get("success_count", 0)
                print(f"     {name:<20} {calls:>8} {avg:>10} {success:>8}")

    print("\n" + "=" * 60)


def print_metric_summary(metric_name: str, metric_result: dict[str, Any]) -> None:
    """Print a summary for a single computed metric."""
    print(f"\n  ── Metric: {metric_name} ──")

    if "error" in metric_result:
        print(f"     ERROR: {metric_result['error']}")
        return

    if metric_name == "latency":
        e2e = metric_result.get("e2e_latency_ms", 0)
        ratio = metric_result.get("parallelism_ratio", 1.0)
        path = metric_result.get("critical_path", [])
        hotspots = metric_result.get("hotspots", [])
        print(f"     E2E Latency:      {e2e / 1000:.2f}s")
        print(f"     Parallelism:      {ratio:.2f}x")
        print(f"     Critical Path:    {' → '.join(path)}")
        if hotspots:
            print(f"     Hotspots:         {len(hotspots)}")
            for h in hotspots:
                print(f"       ⚠ {h['agent']}: {h['duration_ms']:.0f}ms")

    elif metric_name == "throughput":
        rps = metric_result.get("requests_per_second", 0)
        tps = metric_result.get("tokens_per_second", 0)
        cc = metric_result.get("concurrent_capacity", {})
        print(f"     Requests/sec:     {rps:.3f}")
        print(f"     Tokens/sec:       {tps:.1f}")
        print(f"     Max Concurrent:   {cc.get('max_concurrent_agents', 1)}")
        print(f"     Parallel Ratio:   {cc.get('parallel_execution_ratio', 0):.2f}")

    elif metric_name == "resource_utilization":
        mode = metric_result.get("mode", "trace_based")
        cpu = metric_result.get("cpu", {})
        mem = metric_result.get("memory", {})
        print(f"     Mode:             {mode}")
        if mode == "runtime_monitoring":
            print(f"     Avg CPU:          {cpu.get('avg_cpu_percent', 'N/A')}%")
            print(f"     Peak CPU:         {cpu.get('peak_cpu_percent', 'N/A')}%")
            print(f"     Avg Memory:       {mem.get('avg_memory_mb', 'N/A')} MB")
            print(f"     Peak Memory:      {mem.get('peak_memory_mb', 'N/A')} MB")
        else:
            print(f"     Avg Tokens/sec:   {cpu.get('avg_tokens_per_second', 0):.1f}")
            print(f"     Est. Peak Mem:    {mem.get('estimated_peak_memory_mb', 0):.1f} MB")

    elif metric_name == "cost_analysis":
        cost = metric_result.get("estimated_cost_usd", {})
        tokens = metric_result.get("total_tokens", {})
        ratio = metric_result.get("reasoning_token_ratio", 0)
        print(f"     Total Cost:       ${cost.get('total', 0):.6f}")
        print(f"     Total Tokens:     {tokens.get('total', 0):,}")
        print(f"     Reasoning Ratio:  {ratio:.1%}")
        cpt = metric_result.get("cost_per_task", {})
        print(f"     Cost per Task:    ${cpt.get('avg_cost_per_task_usd', 0):.6f}")
        sources = metric_result.get("cost_sources", [])
        print(f"     Cost Sources:     {', '.join(sources)}")

    elif metric_name == "scalability":
        runs = metric_result.get("runs_compared", 1)
        bottleneck = metric_result.get("bottleneck_agent")
        recs = metric_result.get("recommendations", [])
        print(f"     Runs Compared:    {runs}")
        print(f"     Bottleneck:       {bottleneck or 'None identified'}")
        scaling = metric_result.get("scaling_metrics", {})
        for key, val in scaling.items():
            if isinstance(val, dict) and "scaling_type" in val:
                print(f"     {key}:        {val['scaling_type']}")
        if recs:
            print(f"     Recommendations:")
            for rec in recs:
                print(f"       → {rec}")
