"""
Consensus Council Example
=========================
A peer-to-peer MAS where five specialist agents debate a topic as equals,
challenge each other across multiple rounds, and converge on a final
recommendation — no orchestrator, no triage, no hierarchy.

Architecture (Peer-to-Peer / Deliberation):
    optimist     ──┐
    pessimist    ──┤
    pragmatist   ──┼──► (N debate rounds, all peers) ──► consensus_agent ──► db_saver ──► END
    analyst      ──┤
    devil_adv    ──┘

Agents
------
- Optimist Agent      : Champions opportunities, upsides, and best-case paths
- Pessimist Agent     : Surfaces risks, failure modes, and worst-case scenarios
- Pragmatist Agent    : Stress-tests feasibility against real-world constraints
- Data Analyst Agent  : Grounds the debate in evidence, metrics, and research
- Devil's Advocate    : Attacks the emerging consensus to expose blind spots
- Consensus Agent     : Reads all peer positions and synthesises a final verdict

No single agent leads.  Each agent receives the full debate transcript
before composing its own reply, so every voice is informed by every other.

Usage
-----
    from examples.consensus_council import run

    result = run(
        topic="Should we migrate our monolith to microservices?",
        session_id="session-001",
        debate_rounds=2,        # optional, default 2
    )

    print(result["final_consensus"])
    print(result["agent_positions"])   # per-agent summary
    print(result["rounds_completed"])

Returns
-------
    dict:
        messages          – full ordered message log
        final_consensus   – the consensus agent's final verdict string
        agent_positions   – {agent_name: last_position_text}
        rounds_completed  – int
        session_id        – echo of the input session_id
"""

from examples.consensus_council.graph import (
    build_graph,
    execute_deliberation,
    execute_collaboration,   # alias expected by run_example.py
)
from examples.consensus_council.database import setup_database
from examples.consensus_council.state import ConsensusCouncilState
from examples.consensus_council.registry import (
    build_agents_registry,
    build_tools_registry,
    build_communication_graph,
)


def run(topic: str, session_id: str = "default", **kwargs) -> dict:
    """
    Execute a full council deliberation on *topic*.

    Args:
        topic        : The question or proposal the council will debate.
        session_id   : Unique identifier for this deliberation (used for
                       tracing and DB storage).
        **kwargs     : Pass-through config, e.g. ``debate_rounds=3``.

    Returns:
        dict with keys:
            - messages          (list[dict])
            - final_consensus   (str)
            - agent_positions   (dict[str, str])
            - rounds_completed  (int)
            - session_id        (str)
    """
    # Ensure the SQLite schema is ready before any agent writes to it
    setup_database()

    # Delegate all orchestration logic to the CrewAI graph layer
    return execute_deliberation(topic, session_id, **kwargs)


__all__ = [
    # Public entry-point
    "run",
    # Graph helpers (useful for custom wiring)
    "build_graph",
    "execute_deliberation",
    "execute_collaboration",   # alias for run_example.py compatibility
    # Infrastructure
    "setup_database",
    # State
    "ConsensusCouncilState",
    # Registry builders
    "build_agents_registry",
    "build_tools_registry",
    "build_communication_graph",
]