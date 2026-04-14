"""
Research Team Registry
=======================
Introspects agents and tools to build metadata registries
that get embedded in the trace output for evaluation.

This module follows the same adapter pattern as call_center/registry.py
so that `run_example.py` can treat every MAS example identically.
"""

import re
from typing import Dict, List, Any, Optional

from examples.research_team.tools import (
    search_web,
    save_research,
    query_research,
    ALL_TOOLS,
    RESEARCHER_TOOLS,
    DB_SAVER_TOOLS,
)
from examples.research_team.agents import (
    create_orchestrator_agent,
    create_researcher_agent,
    create_writer_agent,
    create_critic_agent,
    create_db_saver_agent,
)


# =============================================================================
# Agent Definitions (detailed metadata for evaluation)
# =============================================================================

_AGENT_DEFINITIONS = [
    {
        "agent_name": "orchestrator_agent",
        "description": "Lead Project Manager — divides the research topic into sub-topics for parallel investigation",
        "system_prompt": """You are the Lead Project Manager for a research team.
Your task is to take a broad research topic and break it down into EXACTLY 2 distinct, focused sub-topics for your two researchers to investigate in parallel.

Return ONLY a JSON object with this exact structure, nothing else:
{
    "sub_topics": ["<Sub-topic 1>", "<Sub-topic 2>"]
}""",
        "tools_bound": [],
        "node_name": "orchestrator",
        "factory_function": "create_orchestrator_agent",
        "can_communicate_with": ["researcher_1_agent", "researcher_2_agent"],
    },
    {
        "agent_name": "researcher_1_agent",
        "description": "Researcher 1 — searches the web and gathers facts on the first sub-topic",
        "system_prompt": """You are Researcher 1. Your assigned sub-topic will be provided.
You MUST use the search_web tool to gather factual information about this topic.
Perform at least 1 search. Then, summarize your findings.
Do NOT output emojis like arrows or checkmarks.""",
        "tools_bound": [t.name for t in RESEARCHER_TOOLS],
        "node_name": "researcher_1",
        "factory_function": "create_researcher_agent",
        "can_communicate_with": ["writer_agent"],
    },
    {
        "agent_name": "researcher_2_agent",
        "description": "Researcher 2 — searches the web and gathers facts on the second sub-topic",
        "system_prompt": """You are Researcher 2. Your assigned sub-topic will be provided.
You MUST use the search_web tool to gather factual information about this topic.
Perform at least 1 search. Then, summarize your findings.
Do NOT output emojis like arrows or checkmarks.""",
        "tools_bound": [t.name for t in RESEARCHER_TOOLS],
        "node_name": "researcher_2",
        "factory_function": "create_researcher_agent",
        "can_communicate_with": ["writer_agent"],
    },
    {
        "agent_name": "writer_agent",
        "description": "Lead Writer — synthesises research findings into a cohesive article",
        "system_prompt": """You are the Lead Writer. Your task is to synthesize research into a cohesive article.
Address previous critiques if provided. Ensure professional formatting and smooth transitions between findings.""",
        "tools_bound": [],
        "node_name": "writer",
        "factory_function": "create_writer_agent",
        "can_communicate_with": ["critic_agent"],
    },
    {
        "agent_name": "critic_agent",
        "description": "Chief Editor — reviews the draft on accuracy, structure, and clarity (scores 1-10)",
        "system_prompt": """You are the Chief Editor and Critic. 
Review the draft provided.

Evaluate it on:
1. Accuracy and Depth (based on logical cohesion)
2. Structure and Flow
3. Clarity and Professional Tone

Return ONLY a JSON object with this exact structure:
{
    "score": <integer from 1-10>,
    "critique": "<detailed feedback on what needs to be fixed or 'Perfect' if score >= 8>",
    "approved": <boolean, true if score >= 8>
}""",
        "tools_bound": [],
        "node_name": "critic",
        "factory_function": "create_critic_agent",
        "can_communicate_with": ["writer_agent", "db_saver_agent"],
    },
    {
        "agent_name": "db_saver_agent",
        "description": "Database Archiver — persists the approved research paper via save_research tool",
        "system_prompt": """You are the Database Archiver.
The research paper has been approved. You MUST use the `save_research` tool to save it.
Include the Topic, Sub-topics, Score, and Revisions in your submission.""",
        "tools_bound": [t.name for t in DB_SAVER_TOOLS],
        "node_name": "db_saver",
        "factory_function": "create_db_saver_agent",
        "can_communicate_with": [],
    },
]


# =============================================================================
# Participation Detection
# =============================================================================

def _detect_agent_participation(route_taken: Optional[str]) -> Dict[str, bool]:
    """
    Determine which agents participated based on the route description.

    The orchestrator, both researchers, writer, and db_saver always participate
    in a complete run. The critic participates at least once; extra revisions
    mean it (and the writer) ran again.
    """
    participation = {
        "orchestrator_agent": True,
        "researcher_1_agent": True,
        "researcher_2_agent": True,
        "writer_agent": True,
        "critic_agent": True,
        "db_saver_agent": True,
    }

    # If there is no route info at all, mark everything as unknown-but-likely
    if not route_taken:
        participation["db_saver_agent"] = False

    return participation


def _count_tool_invocations(messages: list) -> Dict[str, int]:
    """Count tool invocations by inspecting message history."""
    counts: Dict[str, int] = {}
    for msg in messages:
        if getattr(msg, "type", None) == "tool":
            tool_name = getattr(msg, "name", None)
            if tool_name:
                counts[tool_name] = counts.get(tool_name, 0) + 1
    return counts


# =============================================================================
# Registry Builders (public API — same signature as call_center)
# =============================================================================

def build_agents_registry(
    route_taken: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build the agents registry dict for trace embedding.
    """
    participation = _detect_agent_participation(route_taken)

    agents = []
    for defn in _AGENT_DEFINITIONS:
        agents.append({
            "agent_name": defn["agent_name"],
            "description": defn["description"],
            "system_prompt": defn["system_prompt"],
            "tools_bound": defn["tools_bound"],
            "node_name": defn["node_name"],
            "factory_function": defn["factory_function"],
            "can_communicate_with": defn["can_communicate_with"],
            "participated": participation.get(defn["agent_name"], False),
        })

    return {
        "framework_name": "research_team",
        "total_agents": len(agents),
        "agents": agents,
    }


def _extract_tool_schema(tool) -> Dict[str, Any]:
    """Extract JSON-schema for a LangChain tool's parameters."""
    try:
        if hasattr(tool, "args_schema") and tool.args_schema is not None:
            schema = tool.args_schema.schema()
            return {
                "type": schema.get("type", "object"),
                "properties": schema.get("properties", {}),
                "required": schema.get("required", []),
            }
        elif hasattr(tool, "input_schema"):
            schema = tool.input_schema.schema()
            return {
                "type": schema.get("type", "object"),
                "properties": schema.get("properties", {}),
                "required": schema.get("required", []),
            }
    except Exception:
        pass
    return {"type": "object", "properties": {}, "required": []}


def _get_tool_agent_bindings() -> Dict[str, List[str]]:
    """Map each tool name to the agents it is bound to."""
    bindings: Dict[str, List[str]] = {}
    for tool in RESEARCHER_TOOLS:
        bindings.setdefault(tool.name, []).extend([
            "researcher_1_agent", "researcher_2_agent"
        ])
    for tool in DB_SAVER_TOOLS:
        bindings.setdefault(tool.name, []).append("db_saver_agent")
    return bindings


def build_tools_registry(
    messages: Optional[list] = None,
) -> Dict[str, Any]:
    """
    Build the tools registry dict for trace embedding.
    """
    invocation_counts = _count_tool_invocations(messages) if messages else {}
    agent_bindings = _get_tool_agent_bindings()

    tools = []
    for tool in ALL_TOOLS:
        count = invocation_counts.get(tool.name, 0)
        tools.append({
            "tool_name": tool.name,
            "description": tool.description,
            "parameters": _extract_tool_schema(tool),
            "bound_to_agents": agent_bindings.get(tool.name, []),
            "invoked": count > 0,
            "invocation_count": count,
        })

    return {
        "framework_name": "research_team",
        "total_tools": len(tools),
        "tools": tools,
    }


def build_communication_graph(
    route_taken: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build the agent communication graph for trace embedding.
    """
    _COMMUNICATION_EDGES = [
        {
            "source": "orchestrator_agent",
            "target": "researcher_1_agent",
            "condition": "Always (parallel fan-out)",
            "edge_type": "parallel",
        },
        {
            "source": "orchestrator_agent",
            "target": "researcher_2_agent",
            "condition": "Always (parallel fan-out)",
            "edge_type": "parallel",
        },
        {
            "source": "researcher_1_agent",
            "target": "writer_agent",
            "condition": "Research complete",
            "edge_type": "sequential",
        },
        {
            "source": "researcher_2_agent",
            "target": "writer_agent",
            "condition": "Research complete",
            "edge_type": "sequential",
        },
        {
            "source": "writer_agent",
            "target": "critic_agent",
            "condition": "Draft ready for review",
            "edge_type": "sequential",
        },
        {
            "source": "critic_agent",
            "target": "writer_agent",
            "condition": "Draft score < 8 — revision needed",
            "edge_type": "conditional",
        },
        {
            "source": "critic_agent",
            "target": "db_saver_agent",
            "condition": "Draft approved (score >= 8)",
            "edge_type": "conditional",
        },
    ]

    # Determine which edges were traversed
    traversed_edges = set()
    if route_taken:
        rt = route_taken.lower()
        # Orchestrator -> researchers always happens
        traversed_edges.add(("orchestrator_agent", "researcher_1_agent"))
        traversed_edges.add(("orchestrator_agent", "researcher_2_agent"))
        # Researchers -> writer always happens
        traversed_edges.add(("researcher_1_agent", "writer_agent"))
        traversed_edges.add(("researcher_2_agent", "writer_agent"))
        # Writer -> critic always happens
        traversed_edges.add(("writer_agent", "critic_agent"))
        # Revision loop?
        if re.search(r"critic\s*\(x(\d+)\)", rt):
            traversed_edges.add(("critic_agent", "writer_agent"))
        # DB saver
        if "db_saver" in rt:
            traversed_edges.add(("critic_agent", "db_saver_agent"))

    edges = []
    for edge_def in _COMMUNICATION_EDGES:
        edge_key = (edge_def["source"], edge_def["target"])
        edges.append({
            **edge_def,
            "traversed": edge_key in traversed_edges,
        })

    # Adjacency list from definitions
    adjacency_list: Dict[str, List[str]] = {}
    for defn in _AGENT_DEFINITIONS:
        adjacency_list[defn["agent_name"]] = defn["can_communicate_with"]

    return {
        "entry_point": "orchestrator_agent",
        "terminal_agents": ["db_saver_agent"],
        "total_edges": len(edges),
        "edges": edges,
        "adjacency_list": adjacency_list,
    }


# Legacy dicts kept for backward compatibility
TOOL_REGISTRY = {tool.name: tool for tool in ALL_TOOLS}
AGENT_REGISTRY = {
    "orchestrator_agent": create_orchestrator_agent,
    "researcher_1_agent": create_researcher_agent,
    "researcher_2_agent": create_researcher_agent,
    "writer_agent": create_writer_agent,
    "critic_agent": create_critic_agent,
    "db_saver_agent": create_db_saver_agent,
}
COMMUNICATION_GRAPH = {
    "orchestrator_agent": ["researcher_1_agent", "researcher_2_agent"],
    "researcher_1_agent": ["writer_agent"],
    "researcher_2_agent": ["writer_agent"],
    "writer_agent": ["critic_agent"],
    "critic_agent": ["writer_agent", "db_saver_agent"],
    "db_saver_agent": [],
}
