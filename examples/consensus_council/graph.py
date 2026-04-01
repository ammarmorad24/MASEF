"""
Consensus Council Graph
=======================
CrewAI workflow definition for the peer-to-peer deliberation MAS.

This module builds the crew configuration and provides the main entry point.

Architecture
------------
Rather than a directed graph, the council runs a debate loop:

    ┌─────────────────────────────────────────────────────────┐
    │  ROUND 1 … N  (all peers run as equals, no routing)     │
    │                                                         │
    │  optimist ──┐                                           │
    │  pessimist ─┤                                           │
    │  pragmatist ─┼──► transcript grows after every turn     │
    │  analyst ───┤                                           │
    │  devil_adv ─┘                                           │
    └──────────────────────┬──────────────────────────────────┘
                           │  rounds_completed == debate_rounds
                           ▼
                   consensus_agent  ──► save_deliberation ──► END

Each agent in every round receives the FULL transcript of all prior turns,
so every peer is genuinely informed by every other peer before replying.
No agent routes, delegates to, or supervises another.
"""

import json
import os
from typing import Optional

from crewai import Crew, Task, Process, LLM

from core.llm import LLMConfig          # kept for type-hint compat only
from tracing import get_tracer

from examples.consensus_council.state import ConsensusCouncilState
from examples.consensus_council.agents import (
    create_optimist_agent,
    create_pessimist_agent,
    create_pragmatist_agent,
    create_analyst_agent,
    create_devil_agent,
    create_consensus_agent,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_DEBATE_ROUNDS = 2

# Ordered list mirrors the sequence agents speak within each round.
# Devil's advocate always goes last so it can target the emerging consensus.
PEER_AGENT_NAMES = ["optimist", "pessimist", "pragmatist", "analyst", "devil_adv"]


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _format_transcript(messages: list[dict]) -> str:
    """
    Render the accumulated message list into a readable debate transcript.

    Each message dict is expected to have keys: role, round, content.
    """
    if not messages:
        return "(no prior turns — this is the opening round)"

    lines = []
    current_round = None
    for msg in messages:
        r = msg.get("round", "?")
        if r != current_round:
            lines.append(f"\n── Round {r} ──")
            current_round = r
        lines.append(f"[{msg['role'].upper()}]\n{msg['content']}\n")

    return "\n".join(lines)


def _build_peer_tasks(
    peer_agents: list,
    topic: str,
    transcript: str,
    round_num: int,
) -> list[Task]:
    """
    Create one CrewAI Task per peer agent for a single debate round.

    Round 1  → agents open without prior context (transcript is empty placeholder).
    Round 2+ → agents are given the full transcript and expected to respond
               specifically to arguments made by the other peers.
    """
    tasks: list[Task] = []
    is_opening_round = round_num == 1

    for agent, name in zip(peer_agents, PEER_AGENT_NAMES):
        if is_opening_round:
            description = (
                f"DEBATE TOPIC: {topic}\n\n"
                f"This is Round {round_num} — the opening statements.\n"
                f"Present your initial position on the topic. "
                f"Be specific, cite reasoning or evidence that fits your role, "
                f"and set up a clear stance that your peers will be able to respond to."
            )
        else:
            description = (
                f"DEBATE TOPIC: {topic}\n\n"
                f"This is Round {round_num}.\n\n"
                f"FULL DEBATE TRANSCRIPT SO FAR:\n"
                f"{transcript}\n\n"
                f"---\n"
                f"Read every peer's position above carefully. "
                f"Then respond from your own role:\n"
                f"  • Acknowledge the strongest point made against your view.\n"
                f"  • Reinforce or refine your position with new reasoning.\n"
                f"  • Directly challenge the weakest argument on the other side.\n"
                f"Do NOT merely repeat your round-1 opening."
            )

        # Devil's advocate gets extra instruction: attack whatever is winning
        if name == "devil_adv" and not is_opening_round:
            description += (
                "\n\nAdditional instruction for Devil's Advocate: "
                "Identify whichever position currently has the most peer agreement "
                "and construct the strongest possible counter-argument to it. "
                "Your goal is to stress-test the emerging consensus, not to be contrarian for sport."
            )

        tasks.append(
            Task(
                description=description,
                expected_output=(
                    f"A focused {name} position of 150–300 words. "
                    f"No bullet-point lists — write in clear argumentative prose."
                ),
                agent=agent,
            )
        )

    return tasks


def _build_consensus_task(
    consensus_agent,
    topic: str,
    transcript: str,
    session_id: str,
    rounds_completed: int,
) -> Task:
    """
    Create the single consensus synthesis task that runs after all debate rounds.
    """
    return Task(
        description=(
            f"DEBATE TOPIC: {topic}\n\n"
            f"COMPLETE DEBATE TRANSCRIPT ({rounds_completed} round(s)):\n"
            f"{transcript}\n\n"
            f"---\n"
            f"All debate rounds are now complete. Your job:\n"
            f"1. Read every peer position in the transcript above.\n"
            f"2. Synthesise — do not invent new arguments.\n"
            f"3. Produce a structured verdict with exactly these sections:\n"
            f"   RECOMMENDATION  – one clear, decisive sentence.\n"
            f"   KEY TRADE-OFFS  – two or three sentences acknowledging the best\n"
            f"                     counter-arguments raised by the peers.\n"
            f"   ACTION ITEMS    – three concrete, numbered next steps.\n"
            f"4. Call the save_deliberation tool with:\n"
            f"   session_id      = '{session_id}'\n"
            f"   topic           = the topic string above\n"
            f"   final_consensus = your full verdict text\n"
            f"   agent_positions = a JSON string mapping each peer name to a\n"
            f"                     one-sentence summary of their final position\n"
            f"   rounds_completed = {rounds_completed}\n"
        ),
        expected_output=(
            "A structured verdict with RECOMMENDATION, KEY TRADE-OFFS, and ACTION ITEMS "
            "sections, followed by a confirmation that save_deliberation was called."
        ),
        agent=consensus_agent,
    )



def _build_crewai_llm(llm_config: Optional[LLMConfig] = None) -> LLM:
    """
    Build a CrewAI-native LLM from the framework's LLMConfig.

    CrewAI requires its own ``crewai.LLM`` type — it does NOT accept
    LangChain's ``ChatOpenAI``.  We read the same OPENROUTER_API_KEY
    env-var the rest of the framework uses.
    """
    api_key   = os.environ.get("OPENROUTER_API_KEY", "")
    base_url  = "https://openrouter.ai/api/v1"
    model     = "openrouter/openai/gpt-4o-mini"   # sensible default

    if llm_config:
        model    = getattr(llm_config, "model",    model)
        base_url = getattr(llm_config, "base_url", base_url)
        api_key  = getattr(llm_config, "api_key",  api_key)

    return LLM(model=model, base_url=base_url, api_key=api_key)


# ---------------------------------------------------------------------------
# Public API — mirrors call_center's build_graph / execute_query signatures
# ---------------------------------------------------------------------------

def build_graph(llm_config: Optional[LLMConfig] = None) -> dict:
    """
    Instantiate all CrewAI agents and return a reusable graph configuration.

    Unlike LangGraph's compiled graph, the CrewAI "graph" is a dict of
    configured Agent objects that execute_deliberation assembles into Crews
    at runtime (one Crew per debate round + one for the consensus step).

    Args:
        llm_config: Optional LLM configuration (uses OpenRouter defaults if None)

    Returns:
        dict with keys:
            peer_agents     – list[Agent] in PEER_AGENT_NAMES order
            consensus_agent – Agent
    """
    llm = _build_crewai_llm(llm_config)

    return {
        "peer_agents": [
            create_optimist_agent(llm),
            create_pessimist_agent(llm),
            create_pragmatist_agent(llm),
            create_analyst_agent(llm),
            create_devil_agent(llm),
        ],
        "consensus_agent": create_consensus_agent(llm),
    }


def execute_deliberation(
    topic: str,
    session_id: str = "default",
    llm_config: Optional[LLMConfig] = None,
    debate_rounds: int = DEFAULT_DEBATE_ROUNDS,
) -> dict:
    """
    Run a full peer-to-peer council deliberation on *topic*.

    Args:
        topic         : The question or proposal to deliberate on.
        session_id    : Unique identifier for tracing and DB storage.
        llm_config    : Optional LLM configuration.
        debate_rounds : Number of full peer rounds before consensus (default 2).

    Returns:
        dict with keys:
            messages          – full ordered debate transcript (list[dict])
            final_consensus   – the consensus agent's verdict (str)
            agent_positions   – {agent_name: last_position} (dict)
            rounds_completed  – int
            session_id        – str
    """
    tracer = get_tracer(__name__)

    with tracer.start_as_current_span("consensus_council_deliberation") as span:
        span.set_attribute("session.id", session_id)
        span.set_attribute("input.topic", topic)
        span.set_attribute("debate.rounds", debate_rounds)

        # ------------------------------------------------------------------
        # Initialise state
        # ------------------------------------------------------------------
        graph_config   = build_graph(llm_config)
        peer_agents    = graph_config["peer_agents"]
        consensus_agnt = graph_config["consensus_agent"]

        state: ConsensusCouncilState = {
            "messages":         [],
            "topic":            topic,
            "agent_positions":  {},
            "debate_round":     1,
            "rounds_completed": 0,
            "final_consensus":  "",
            "status":           "deliberating",
            "session_id":       session_id,
        }

        # ------------------------------------------------------------------
        # Debate rounds  (P2P loop — no routing, no hierarchy)
        # ------------------------------------------------------------------
        for round_num in range(1, debate_rounds + 1):
            state["debate_round"] = round_num
            transcript = _format_transcript(state["messages"])

            tasks = _build_peer_tasks(peer_agents, topic, transcript, round_num)

            round_crew = Crew(
                agents=peer_agents,
                tasks=tasks,
                process=Process.sequential,   # sequential within the round
                verbose=True,
            )
            round_crew.kickoff()

            # Collect each peer's output into state
            for task, agent_name in zip(tasks, PEER_AGENT_NAMES):
                output_text = task.output.raw if task.output else ""

                state["agent_positions"][agent_name] = output_text
                state["messages"].append({
                    "role":    agent_name,
                    "round":   round_num,
                    "content": output_text,
                })

            state["rounds_completed"] = round_num
            span.set_attribute(f"round.{round_num}.completed", True)

        # ------------------------------------------------------------------
        # Consensus step
        # ------------------------------------------------------------------
        state["status"]  = "consensus"
        final_transcript = _format_transcript(state["messages"])

        consensus_task = _build_consensus_task(
            consensus_agnt,
            topic,
            final_transcript,
            session_id,
            state["rounds_completed"],
        )

        consensus_crew = Crew(
            agents=[consensus_agnt],
            tasks=[consensus_task],
            process=Process.sequential,
            verbose=True,
        )
        consensus_crew.kickoff()

        final_consensus = consensus_task.output.raw if consensus_task.output else ""
        state["final_consensus"] = final_consensus
        state["status"] = "complete"

        span.set_attribute("output.consensus", final_consensus[:500])

        # ------------------------------------------------------------------
        # Return  (mirrors call_center's execute_query return shape)
        # ------------------------------------------------------------------
        return {
            "messages":          state["messages"],
            "final_consensus":   final_consensus,
            "agent_positions":   state["agent_positions"],
            "rounds_completed":  state["rounds_completed"],
            "session_id":        session_id,
        }


# ---------------------------------------------------------------------------
# Alias  — run_example.py discovers entry points by the pattern
# execute_<something>, so we expose both names from this module.
# ---------------------------------------------------------------------------
execute_collaboration = execute_deliberation