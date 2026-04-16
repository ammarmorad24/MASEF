"""
Human-readable summary printer for Tool Layer results.
"""

from __future__ import annotations

from layers.tools.models import ToolLayerResult, SessionToolView


def print_summary(result: ToolLayerResult) -> None:
    """Print a concise, readable summary of the Tool Layer extraction."""

    sep = "=" * 70
    thin = "-" * 70

    print(sep)
    print("  TOOL LAYER -- Extraction Summary")
    print(sep)
    print(f"  Framework       : {result.framework_name}")
    print(f"  Export Time     : {result.export_time}")
    print(f"  Total Tools     : {result.total_tools}  "
          f"(invoked: {result.total_invoked_tools})")
    print(f"  Total Tool Calls: {result.total_tool_calls}")
    print(f"  Total Tool Time : {result.total_tool_time_ms:.2f} ms")
    print(f"  Total Tokens    : {result.total_tokens}  "
          f"(prompt: {result.total_prompt_tokens}, "
          f"completion: {result.total_completion_tokens})")
    print(f"  Total Cost      : ${result.total_cost:.6f}" if result.total_cost else
          "  Total Cost      : --")
    print()

    # --- Tool Profiles ---
    print(thin)
    print("  TOOL PROFILES")
    print(thin)
    for name, profile in result.tool_profiles.items():
        inv_str = f"{profile.invocation_count}x" if profile.invocation_count > 0 else "NOT INVOKED"
        print(f"==========\n  * {name}  [{inv_str}]")
        print(f"    Bound to: {profile.bound_to_agents}")
        # desc_short = (profile.description[:80] + "...") if len(profile.description) > 80 else profile.description
        desc_short = profile.description
        print(f"    Desc    : {desc_short}")
    print()

    # --- Per-session details ---
    for i, sess in enumerate(result.sessions, 1):
        _print_session(sess, i)


def _print_session(sess: SessionToolView, num: int) -> None:
    sep = "=" * 70
    thin = "-" * 70

    print(sep)
    print(f"  SESSION {num}   id={sess.session_id}")
    print(sep)
    print(f"  Tool Calls: {sess.total_tool_calls}  "
          f"(ok: {sess.successful_tool_calls}, "
          f"fail: {sess.failed_tool_calls})")
    print(f"  Tool Time : {sess.total_tool_time_ms:.2f} ms")
    print()

    # Invocations
    print(f"  Invocations ({len(sess.tool_invocations)}):")
    for inv in sess.tool_invocations:
        dur = f"{inv.duration_ms:.2f}ms" if inv.duration_ms is not None else "--"
        step_str = f"step {inv.step}" if inv.step is not None else "--"
        print(f"    [{inv.status:7s}] {inv.tool_name}  "
              f"by {inv.calling_agent}  ({dur}, {step_str})")
        args_short = str(inv.arguments)
        if len(args_short) > 80:
            args_short = args_short[:80] + "..."
        print(f"             args  : {args_short}")
        result_short = inv.result.replace("\n", " ").strip()
        if len(result_short) > 100:
            result_short = result_short[:100] + "..."
        print(f"             result: {result_short}")
        if inv.llm_model:
            print(f"             llm   : {inv.llm_model}  "
                  f"tokens={inv.llm_total_tokens}  "
                  f"cost=${inv.llm_cost:.6f}" if inv.llm_cost else
                  f"             llm   : {inv.llm_model}  "
                  f"tokens={inv.llm_total_tokens}")
    print()

    # Per-agent knowledge summary
    if sess.agent_knowledge:
        print(thin)
        print("  AGENT PRIVATE KNOWLEDGE")
        print(thin)
        for agent_name, knowledge in sess.agent_knowledge.items():
            print(f"  * {agent_name}: "
                  f"{knowledge.total_calls} calls "
                  f"({knowledge.successful_calls} ok, "
                  f"{knowledge.failed_calls} fail)")
            for i, fact in enumerate(knowledge.facts_received, 1):
                fact_short = fact.replace("\n", " ").strip()
                if len(fact_short) > 100:
                    fact_short = fact_short[:100] + "..."
                print(f"    fact {i}: {fact_short}")
        print()
