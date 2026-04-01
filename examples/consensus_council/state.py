"""
Consensus Council State
=======================
State schema for the peer-to-peer deliberation workflow.
"""

from typing import Annotated, Optional
from typing_extensions import TypedDict


# ---------------------------------------------------------------------------
# Custom reducer  (mirrors LangGraph's add_messages for CrewAI workflows)
# ---------------------------------------------------------------------------

def add_peer_messages(current: list, new: list | dict) -> list:
    """
    Append-only reducer for the peer debate transcript.

    Accepts either a single message dict or a list of message dicts and
    appends them to the existing transcript — no deduplication, no
    overwrite — so every agent turn is preserved in arrival order.

    Message schema (each entry):
        {
            "role"    : str   – agent name, e.g. "optimist" | "pessimist" …
            "round"   : int   – debate round this message belongs to
            "content" : str   – the agent's position / rebuttal text
        }

    Args:
        current : Existing message list held in state.
        new     : One new message dict  OR  a list of new message dicts.

    Returns:
        New list with *new* appended after *current*.
    """
    if isinstance(new, dict):
        new = [new]
    return current + new


# ---------------------------------------------------------------------------
# State schema
# ---------------------------------------------------------------------------

class ConsensusCouncilState(TypedDict):
    """
    State schema for the Consensus Council P2P MAS.

    Attributes:
        messages         : Full ordered debate transcript — every peer turn
                           across every round, accumulated via
                           ``add_peer_messages``.
        topic            : The question or proposal being deliberated.
        agent_positions  : Latest position snapshot per peer agent.
                           Keys are agent names; values are the text of
                           that agent's most recent contribution.
                           Updated after each agent speaks in a round.
        debate_round     : 1-based index of the round currently executing.
        rounds_completed : How many full debate rounds have finished.
                           Used by the graph to decide when to hand off
                           to the consensus agent.
        final_consensus  : The consensus agent's synthesised verdict.
                           Empty string until the consensus step runs.
        status           : Lifecycle marker for the deliberation.
                           One of:
                               "deliberating"  – peers are actively debating
                               "consensus"     – consensus agent is writing
                               "complete"      – result saved to DB, workflow done
        session_id       : Unique identifier for this deliberation session,
                           used for tracing and DB storage.
    """
    messages: Annotated[list, add_peer_messages]
    topic: str
    agent_positions: dict[str, str]          # {agent_name: latest_position}
    debate_round: int                        # current round (starts at 1)
    rounds_completed: int                    # rounds fully finished
    final_consensus: str                     # empty until consensus step
    status: str                              # deliberating | consensus | complete
    session_id: str