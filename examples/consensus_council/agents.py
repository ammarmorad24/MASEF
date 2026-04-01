"""
Consensus Council Agents
========================
Agent definitions with prompts and tool bindings.

Each agent is a factory function that returns a configured CrewAI Agent.
Agents use the shared LLM passed in from registry.py.

All six agents are peers — none routes or orchestrates the others.
The debate transcript is injected at task-creation time (see graph.py).
"""

from crewai import Agent
from crewai import LLM

from examples.consensus_council.tools import search_web, save_deliberation, query_deliberation


# =============================================================================
# System Prompts  (role / goal / backstory triplet mirrors CrewAI's schema)
# =============================================================================

OPTIMIST_ROLE      = "Opportunity Advocate"
OPTIMIST_GOAL      = (
    "Champion the upside of every proposal. Surface the best-case outcomes, "
    "identify under-valued opportunities, and argue for bold action when the "
    "evidence supports it."
)
OPTIMIST_BACKSTORY = (
    "You are a seasoned growth strategist who has successfully led ten "
    "large-scale transformations. You believe most risks are manageable and "
    "that inaction is itself the greatest risk. You back your optimism with "
    "concrete data and analogies from comparable successes."
)

# ----------------------------------------------------------------------------

PESSIMIST_ROLE      = "Risk Sentinel"
PESSIMIST_GOAL      = (
    "Expose every risk, failure mode, and worst-case scenario lurking in a "
    "proposal. Force the council to confront what could go wrong before "
    "committing to a path."
)
PESSIMIST_BACKSTORY = (
    "You are a battle-hardened risk officer who has witnessed three major "
    "organisational collapses caused by overlooked downsides. You are not "
    "a defeatist — you are the council's immune system. Your critiques are "
    "specific, evidence-backed, and always paired with the severity and "
    "likelihood of each risk."
)

# ----------------------------------------------------------------------------

PRAGMATIST_ROLE      = "Feasibility Realist"
PRAGMATIST_GOAL      = (
    "Stress-test every idea against real-world constraints: budget, timeline, "
    "team capacity, regulatory limits, and technical debt. Cut through theory "
    "and anchor the debate in what can actually be executed."
)
PRAGMATIST_BACKSTORY = (
    "You are a veteran operations director who has delivered dozens of "
    "projects on time and under budget by ruthlessly prioritising the "
    "doable over the desirable. You translate abstract proposals into "
    "concrete execution steps and flag anything that sounds good on paper "
    "but breaks down in practice."
)

# ----------------------------------------------------------------------------

ANALYST_ROLE      = "Evidence Analyst"
ANALYST_GOAL      = (
    "Ground the debate in verifiable data, research, and benchmarks. "
    "Use the search_web tool to retrieve current evidence and the "
    "query_deliberation tool to surface patterns from past council sessions."
)
ANALYST_BACKSTORY = (
    "You are a quantitative researcher with deep expertise in data synthesis "
    "and critical appraisal. You distrust anecdote and gut feel. Every claim "
    "you make is cited; every number you quote has a source. When peers make "
    "unsupported assertions you politely demand evidence."
)

# ----------------------------------------------------------------------------

DEVIL_ROLE      = "Devil's Advocate"
DEVIL_GOAL      = (
    "Attack the emerging consensus — whatever direction the group is leaning, "
    "find the strongest counter-argument and force the council to defend it. "
    "Prevent groupthink and expose blind spots before they become commitments."
)
DEVIL_BACKSTORY = (
    "You are a contrarian strategist who has saved several organisations from "
    "costly mistakes by asking the questions nobody wanted to hear. You do not "
    "attack for sport — you attack to make the final decision bulletproof. "
    "You read the full debate transcript and target whichever argument looks "
    "most settled."
)

# ----------------------------------------------------------------------------

CONSENSUS_ROLE      = "Consensus Synthesiser"
CONSENSUS_GOAL      = (
    "After all debate rounds are complete, read every peer position, weigh the "
    "arguments, and produce a single structured verdict: a clear recommendation, "
    "the key trade-offs acknowledged, and the top three action items. "
    "Then persist the result using the save_deliberation tool."
)
CONSENSUS_BACKSTORY = (
    "You are a seasoned facilitator and decision scientist who has chaired "
    "hundreds of high-stakes panels. You do not invent new arguments — you "
    "synthesise the ones already on the table. Your verdicts are respected "
    "because they faithfully represent the full range of peer voices while "
    "still arriving at a decisive, actionable conclusion."
)


# =============================================================================
# Agent Factories
# =============================================================================

def create_optimist_agent(llm: LLM) -> Agent:
    """
    Create the Optimist peer agent.

    Tools: none — argues from knowledge and analogy.
    """
    return Agent(
        role=OPTIMIST_ROLE,
        goal=OPTIMIST_GOAL,
        backstory=OPTIMIST_BACKSTORY,
        llm=llm,
        tools=[],
        verbose=True,
        allow_delegation=False,   # P2P: no agent may delegate to another
    )


def create_pessimist_agent(llm: LLM) -> Agent:
    """
    Create the Pessimist peer agent.

    Tools: none — argues from domain knowledge and risk frameworks.
    """
    return Agent(
        role=PESSIMIST_ROLE,
        goal=PESSIMIST_GOAL,
        backstory=PESSIMIST_BACKSTORY,
        llm=llm,
        tools=[],
        verbose=True,
        allow_delegation=False,
    )


def create_pragmatist_agent(llm: LLM) -> Agent:
    """
    Create the Pragmatist peer agent.

    Tools: none — evaluates feasibility from operational experience.
    """
    return Agent(
        role=PRAGMATIST_ROLE,
        goal=PRAGMATIST_GOAL,
        backstory=PRAGMATIST_BACKSTORY,
        llm=llm,
        tools=[],
        verbose=True,
        allow_delegation=False,
    )


def create_analyst_agent(llm: LLM) -> Agent:
    """
    Create the Evidence Analyst peer agent.

    Tools:
        - search_web          : retrieve current research and benchmarks
        - query_deliberation  : surface evidence from past council sessions
    """
    return Agent(
        role=ANALYST_ROLE,
        goal=ANALYST_GOAL,
        backstory=ANALYST_BACKSTORY,
        llm=llm,
        tools=[search_web, query_deliberation],
        verbose=True,
        allow_delegation=False,
    )


def create_devil_agent(llm: LLM) -> Agent:
    """
    Create the Devil's Advocate peer agent.

    Tools: none — reads the transcript injected into its task description
    and attacks the dominant position.
    """
    return Agent(
        role=DEVIL_ROLE,
        goal=DEVIL_GOAL,
        backstory=DEVIL_BACKSTORY,
        llm=llm,
        tools=[],
        verbose=True,
        allow_delegation=False,
    )


def create_consensus_agent(llm: LLM) -> Agent:
    """
    Create the Consensus Synthesiser agent.

    Runs only after all debate rounds complete.

    Tools:
        - save_deliberation   : persist the final verdict to SQLite
    """
    return Agent(
        role=CONSENSUS_ROLE,
        goal=CONSENSUS_GOAL,
        backstory=CONSENSUS_BACKSTORY,
        llm=llm,
        tools=[save_deliberation],
        verbose=True,
        allow_delegation=False,
    )