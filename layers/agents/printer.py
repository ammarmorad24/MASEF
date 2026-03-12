"""Human-readable summary printer for Agent Layer results."""

from __future__ import annotations

from layers.agents.models import AgentLayerResult, SessionAgentView


def print_summary(result: AgentLayerResult) -> None:
    """Print a concise, readable summary of the Agent Layer extraction."""

    sep = "=" * 70
    thin = "-" * 70

    print(sep)
    print("  AGENT LAYER — Extraction Summary")
    print(sep)
    print(f"  Framework     : {result.framework_name}")
    print(f"  Export Time   : {result.export_time}")
    print(f"  Total Agents  : {result.total_agents}  "
          f"(participating: {result.total_participating_agents})")
    print(f"  Total Sessions: {result.total_sessions}")
    print()

    # --- Agent Profiles ---
    print(thin)
    print("  AGENT PROFILES")
    print(thin)
    for name, profile in result.agent_profiles.items():
        flags = []
        if name == result.entry_point:
            flags.append("ENTRY")
        if name in result.terminal_agents:
            flags.append("TERMINAL")
        if not profile.participated:
            flags.append("INACTIVE")
        flag_str = f"  [{', '.join(flags)}]" if flags else ""
        print(f"  • {name}{flag_str}")
        print(f"    Description : {profile.description}")
        print(f"    Node        : {profile.framework_node}")
        print(f"    Tools bound : {profile.tools_bound or '(none)'}")
        print(f"    Talks to    : {profile.can_communicate_with or '(none)'}")
        print()

    # --- Communication Graph ---
    print(thin)
    print("  COMMUNICATION GRAPH")
    print(thin)
    print(f"  Entry point   : {result.entry_point}")
    print(f"  Terminal agents: {result.terminal_agents}")
    print()
    for edge in result.communication_edges:
        trav = "✓" if edge.traversed else "✗"
        print(f"  [{trav}]  {edge.source}  →  {edge.target}")
        print(f"        type: {edge.edge_type}  |  condition: {edge.condition}")
    print()

    # --- Per-session details ---
    for i, sess in enumerate(result.sessions, 1):
        _print_session(sess, i)


def _print_session(sess: SessionAgentView, num: int) -> None:
    sep = "=" * 70
    thin = "-" * 70

    print(sep)
    print(f"  SESSION {num}   id={sess.session_id}")
    print(sep)
    print(f"  Trace ID      : {sess.trace_id}")
    print(f"  Input query   : {_shorten(sess.input_query, 100)}")
    print(f"  Final output  : {_shorten(sess.final_output, 120)}")
    print(f"  Route taken   : {sess.route_taken}")
    print(f"  Duration      : {sess.duration_ms:.1f} ms" if sess.duration_ms else "  Duration      : —")
    print(f"  Active agents : {sess.active_agents}")
    print()

    # Handoffs
    print(f"  Handoffs ({len(sess.handoffs)}):")
    for hf in sess.handoffs:
        step_str = f"step {hf.step}" if hf.step is not None else "—"
        print(f"    {step_str}: {hf.source_agent} → {hf.target_agent}")
    print()

    # Agent Invocations
    print(f"  Invocations ({len(sess.agent_invocations)}):")
    for inv in sess.agent_invocations:
        intent_short = _shorten(inv.intent, 60)
        next_ag = inv.next_agent or "—"
        avail = inv.available_agents or []
        dur_str = f"{inv.duration_ms:.1f}ms" if inv.duration_ms is not None else "—"
        print(f"    {inv.step_id}  {inv.agent_name}  "
              f"({dur_str}, {inv.status})")
        print(f"           intent: {intent_short}")
        print(f"           next_agent: {next_ag}  |  available: {avail}")
    print()


def _shorten(text: str | None, max_len: int) -> str:
    if text is None:
        return "(none)"
    text = text.replace("\n", " ").strip()
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text
