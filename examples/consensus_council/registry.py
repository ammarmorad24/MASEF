"""
Consensus Council Registry
==========================
Introspects agents and tools to build metadata registries
that get embedded in the trace output for evaluation.

This module dynamically extracts agent/tool definitions from
the existing source files (agents.py, tools.py) so the trace
includes a complete picture of what was available — not just
what was used.
"""

from typing import Any, Dict, List, Optional

from examples.consensus_council.agents import (
    # Role / goal / backstory constants (CrewAI equiv. of system prompts)
    OPTIMIST_ROLE,   OPTIMIST_GOAL,   OPTIMIST_BACKSTORY,
    PESSIMIST_ROLE,  PESSIMIST_GOAL,  PESSIMIST_BACKSTORY,
    PRAGMATIST_ROLE, PRAGMATIST_GOAL, PRAGMATIST_BACKSTORY,
    ANALYST_ROLE,    ANALYST_GOAL,    ANALYST_BACKSTORY,
    DEVIL_ROLE,      DEVIL_GOAL,      DEVIL_BACKSTORY,
    CONSENSUS_ROLE,  CONSENSUS_GOAL,  CONSENSUS_BACKSTORY,
)
from examples.consensus_council.tools import (
    search_web,
    save_deliberation,
    query_deliberation,
    ANALYST_TOOLS,
    CONSENSUS_TOOLS,
    ALL_TOOLS,
)


# =============================================================================
# Agent Definitions  (static metadata — mirrors call_center's _AGENT_DEFINITIONS)
# =============================================================================

# In a P2P topology every peer communicates with every other peer (via the
# shared debate transcript) and then passes the full transcript to the
# consensus agent.  That relationship is captured in can_communicate_with.
_ALL_PEER_NAMES = [
    "optimist_agent",
    "pessimist_agent",
    "pragmatist_agent",
    "analyst_agent",
    "devil_adv_agent",
]

_AGENT_DEFINITIONS = [
    {
        "agent_name":          "optimist_agent",
        "description":         "Champions opportunities, upsides, and best-case paths",
        "role":                OPTIMIST_ROLE,
        "goal":                OPTIMIST_GOAL,
        "backstory":           OPTIMIST_BACKSTORY,
        "tools_bound":         [],
        "factory_function":    "create_optimist_agent",
        "agent_type":          "peer",
        "can_communicate_with": [n for n in _ALL_PEER_NAMES if n != "optimist_agent"]
                                + ["consensus_agent"],
    },
    {
        "agent_name":          "pessimist_agent",
        "description":         "Surfaces risks, failure modes, and worst-case scenarios",
        "role":                PESSIMIST_ROLE,
        "goal":                PESSIMIST_GOAL,
        "backstory":           PESSIMIST_BACKSTORY,
        "tools_bound":         [],
        "factory_function":    "create_pessimist_agent",
        "agent_type":          "peer",
        "can_communicate_with": [n for n in _ALL_PEER_NAMES if n != "pessimist_agent"]
                                + ["consensus_agent"],
    },
    {
        "agent_name":          "pragmatist_agent",
        "description":         "Stress-tests feasibility against real-world constraints",
        "role":                PRAGMATIST_ROLE,
        "goal":                PRAGMATIST_GOAL,
        "backstory":           PRAGMATIST_BACKSTORY,
        "tools_bound":         [],
        "factory_function":    "create_pragmatist_agent",
        "agent_type":          "peer",
        "can_communicate_with": [n for n in _ALL_PEER_NAMES if n != "pragmatist_agent"]
                                + ["consensus_agent"],
    },
    {
        "agent_name":          "analyst_agent",
        "description":         "Grounds the debate in verifiable data and current research",
        "role":                ANALYST_ROLE,
        "goal":                ANALYST_GOAL,
        "backstory":           ANALYST_BACKSTORY,
        "tools_bound":         [t.name for t in ANALYST_TOOLS],
        "factory_function":    "create_analyst_agent",
        "agent_type":          "peer",
        "can_communicate_with": [n for n in _ALL_PEER_NAMES if n != "analyst_agent"]
                                + ["consensus_agent"],
    },
    {
        "agent_name":          "devil_adv_agent",
        "description":         "Attacks the emerging consensus to prevent groupthink",
        "role":                DEVIL_ROLE,
        "goal":                DEVIL_GOAL,
        "backstory":           DEVIL_BACKSTORY,
        "tools_bound":         [],
        "factory_function":    "create_devil_agent",
        "agent_type":          "peer",
        "can_communicate_with": [n for n in _ALL_PEER_NAMES if n != "devil_adv_agent"]
                                + ["consensus_agent"],
    },
    {
        "agent_name":          "consensus_agent",
        "description":         "Synthesises all peer positions into a final verdict and persists it",
        "role":                CONSENSUS_ROLE,
        "goal":                CONSENSUS_GOAL,
        "backstory":           CONSENSUS_BACKSTORY,
        "tools_bound":         [t.name for t in CONSENSUS_TOOLS],
        "factory_function":    "create_consensus_agent",
        "agent_type":          "synthesiser",     # not a peer; runs after debate
        "can_communicate_with": [],               # terminal node
    },
]


# =============================================================================
# Participation Detection
# =============================================================================

def _detect_agent_participation(
    agent_positions: Optional[Dict[str, str]] = None,
) -> Dict[str, bool]:
    """
    Determine which agents contributed during a deliberation.

    Peer agents are considered to have participated if they produced a
    non-empty position string.  The consensus agent participated if
    ``final_consensus`` was produced (checked by the caller via
    ``build_agents_registry``).

    Args:
        agent_positions: {agent_name: last_position_text} from execution result.
                         Uses the short names from graph.py (e.g. "optimist"),
                         so we match with startswith for robustness.

    Returns:
        Dict mapping full agent_name (with _agent suffix) -> participated bool
    """
    if not agent_positions:
        return {defn["agent_name"]: False for defn in _AGENT_DEFINITIONS}

    participation: Dict[str, bool] = {}
    for defn in _AGENT_DEFINITIONS:
        if defn["agent_type"] == "synthesiser":
            # consensus_agent participation is set separately in build_agents_registry
            participation[defn["agent_name"]] = False
            continue

        # Short name used in graph.py: "optimist", "devil_adv", etc.
        short_name = defn["agent_name"].replace("_agent", "")
        position   = agent_positions.get(short_name, "")
        participation[defn["agent_name"]] = bool(position and position.strip())

    return participation


def _count_tool_invocations(messages: Optional[list] = None) -> Dict[str, int]:
    """
    Heuristically count tool invocations from the debate message list.

    CrewAI does not surface tool call records in the transcript the same way
    LangGraph does, so we scan message content for tool-signature markers
    (e.g. ``[Tool: search_web]`` prefixes that CrewAI injects in verbose
    mode) and fall back to zero for any tool not mentioned.

    Args:
        messages: list of {role, round, content} dicts from execution result.

    Returns:
        Dict mapping tool_name -> invocation count
    """
    if not messages:
        return {}

    counts: Dict[str, int] = {}
    tool_names = [t.name for t in ALL_TOOLS]

    for msg in messages:
        content = msg.get("content", "") if isinstance(msg, dict) else ""
        for tool_name in tool_names:
            # CrewAI verbose output includes lines like "Using tool: search_web"
            if f"Using tool: {tool_name}" in content or f"[{tool_name}]" in content:
                counts[tool_name] = counts.get(tool_name, 0) + 1

    return counts


# =============================================================================
# Registry Builders
# =============================================================================

def build_agents_registry(
    agent_positions: Optional[Dict[str, str]] = None,
    final_consensus: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build the agents registry dict for trace embedding.

    Args:
        agent_positions : {agent_name: last_position} from execution result.
        final_consensus : Verdict text — non-empty means consensus_agent ran.

    Returns:
        Complete agents registry dict ready for JSON serialization.
    """
    participation = _detect_agent_participation(agent_positions)

    # Consensus agent participated if a verdict was produced
    participation["consensus_agent"] = bool(
        final_consensus and final_consensus.strip()
    )

    agents = []
    for defn in _AGENT_DEFINITIONS:
        agents.append({
            "agent_name":          defn["agent_name"],
            "description":         defn["description"],
            "role":                defn["role"],
            "goal":                defn["goal"],
            "backstory":           defn["backstory"],
            "tools_bound":         defn["tools_bound"],
            "factory_function":    defn["factory_function"],
            "agent_type":          defn["agent_type"],
            "can_communicate_with": defn["can_communicate_with"],
            "participated":        participation.get(defn["agent_name"], False),
        })

    return {
        "framework_name": "consensus_council",
        "architecture":   "peer_to_peer",
        "total_agents":   len(agents),
        "peer_count":     sum(1 for a in agents if a["agent_type"] == "peer"),
        "agents":         agents,
    }


def _extract_tool_schema(crewai_tool) -> Dict[str, Any]:
    """
    Extract the parameter schema from a CrewAI / LangChain-compatible tool.

    CrewAI tools built with @tool expose an ``args_schema`` (Pydantic model)
    identical to LangChain's @tool, so the extraction logic is the same.

    Args:
        crewai_tool: A @tool-decorated callable.

    Returns:
        JSON Schema dict describing the tool's input parameters.
    """
    try:
        if hasattr(crewai_tool, "args_schema") and crewai_tool.args_schema is not None:
            schema = crewai_tool.args_schema.schema()
            return {
                "type":       schema.get("type", "object"),
                "properties": schema.get("properties", {}),
                "required":   schema.get("required", []),
            }
        if hasattr(crewai_tool, "input_schema"):
            schema = crewai_tool.input_schema.schema()
            return {
                "type":       schema.get("type", "object"),
                "properties": schema.get("properties", {}),
                "required":   schema.get("required", []),
            }
    except Exception:
        pass

    return {"type": "object", "properties": {}, "required": []}


def _get_tool_agent_bindings() -> Dict[str, List[str]]:
    """
    Map each tool name to the list of agents it is bound to.

    Returns:
        Dict mapping tool_name -> [agent_name, ...]
    """
    bindings: Dict[str, List[str]] = {}

    for tool in ANALYST_TOOLS:
        bindings.setdefault(tool.name, []).append("analyst_agent")

    for tool in CONSENSUS_TOOLS:
        bindings.setdefault(tool.name, []).append("consensus_agent")

    return bindings


def build_tools_registry(
    messages: Optional[list] = None,
) -> Dict[str, Any]:
    """
    Build the tools registry dict for trace embedding.

    Args:
        messages: Message history from execution result (for invocation counting).

    Returns:
        Complete tools registry dict ready for JSON serialization.
    """
    invocation_counts = _count_tool_invocations(messages) if messages else {}
    agent_bindings    = _get_tool_agent_bindings()

    tools = []
    for tool in ALL_TOOLS:
        count = invocation_counts.get(tool.name, 0)
        tools.append({
            "tool_name":        tool.name,
            "description":      tool.description,
            "parameters":       _extract_tool_schema(tool),
            "bound_to_agents":  agent_bindings.get(tool.name, []),
            "invoked":          count > 0,
            "invocation_count": count,
        })

    return {
        "framework_name": "consensus_council",
        "total_tools":    len(tools),
        "tools":          tools,
    }


def build_communication_graph(
    agent_positions: Optional[Dict[str, str]] = None,
    final_consensus: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build the agent communication graph for trace embedding.

    Captures all possible inter-agent communication paths and marks which
    edges were actually traversed in the execution.

    In a P2P architecture every peer-to-peer edge is traversed in every
    debate round (all agents read the full transcript), so traversal is
    determined by whether the source agent participated.

    Args:
        agent_positions : From execution result — determines peer participation.
        final_consensus : Non-empty means all peer→consensus edges were traversed.

    Returns:
        Communication graph dict ready for JSON serialization.
    """
    participation = _detect_agent_participation(agent_positions)
    consensus_ran  = bool(final_consensus and final_consensus.strip())

    # ------------------------------------------------------------------
    # Build all possible edges
    # ------------------------------------------------------------------
    edges: List[Dict[str, Any]] = []

    # Peer ↔ peer edges (bidirectional via shared transcript)
    for i, src in enumerate(_ALL_PEER_NAMES):
        for tgt in _ALL_PEER_NAMES[i + 1:]:
            traversed = participation.get(src, False) and participation.get(tgt, False)
            edges.append({
                "source":     src,
                "target":     tgt,
                "condition":  "Shared debate transcript (bidirectional read)",
                "edge_type":  "peer_to_peer",
                "traversed":  traversed,
            })

    # Peer → consensus edges
    for peer in _ALL_PEER_NAMES:
        traversed = participation.get(peer, False) and consensus_ran
        edges.append({
            "source":    peer,
            "target":    "consensus_agent",
            "condition": "After all debate rounds complete",
            "edge_type": "peer_to_synthesiser",
            "traversed": traversed,
        })

    # ------------------------------------------------------------------
    # Adjacency list  (from static definitions)
    # ------------------------------------------------------------------
    adjacency_list: Dict[str, List[str]] = {
        defn["agent_name"]: defn["can_communicate_with"]
        for defn in _AGENT_DEFINITIONS
    }

    return {
        "entry_point":     "all_peers_simultaneously",   # no single entry point
        "terminal_agents": ["consensus_agent"],
        "total_edges":     len(edges),
        "edges":           edges,
        "adjacency_list":  adjacency_list,
    }