"""
Data Analysis Team Registry
=============================
Introspects agents and tools to build metadata registries
that get embedded in the trace output for evaluation.

This module follows the same adapter pattern as research_team/registry.py.
"""

import re
from typing import Dict, List, Any, Optional

from examples.data_analysis.agents import (
    _AGENT_DEFINITIONS,
    AGENT_REGISTRY,
)
from examples.data_analysis.tools import (
    ANALYSIS_TOOLS,
    INSIGHT_TOOLS,
    REPORT_TOOLS,
    ALL_TOOLS,
)

def _detect_agent_participation(route_taken: Optional[str]) -> Dict[str, bool]:
    """
    Determine which agents participated based on the route description.
    """
    participation = {
        "planner_agent": True,
        "coder_agent": True,
        "analyst_agent": True,
        "reporter_agent": True,
    }

    if not route_taken:
        participation["reporter_agent"] = False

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
        "framework_name": "data_analysis_team",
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

    for tool in ANALYSIS_TOOLS:
        bindings.setdefault(tool.name, []).append("coder_agent")

    for tool in INSIGHT_TOOLS:
        bindings.setdefault(tool.name, []).append("analyst_agent")

    for tool in REPORT_TOOLS:
        bindings.setdefault(tool.name, []).append("reporter_agent")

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
        "framework_name": "data_analysis_team",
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
            "source": "planner_agent",
            "target": "coder_agent",
            "condition": "Plan complete",
            "edge_type": "sequential",
        },
        {
            "source": "coder_agent",
            "target": "analyst_agent",
            "condition": "Code executed successfully",
            "edge_type": "sequential",
        },
        {
            "source": "coder_agent",
            "target": "reporter_agent",
            "condition": "Code execution failed",
            "edge_type": "conditional",
        },
        {
            "source": "analyst_agent",
            "target": "reporter_agent",
            "condition": "Analysis complete",
            "edge_type": "sequential",
        },
    ]

    # Determine which edges were traversed
    traversed_edges = set()
    if route_taken:
        rt = route_taken.lower()

        if "planner" in rt and "coder" in rt:
            traversed_edges.add(("planner_agent", "coder_agent"))

        if "coder" in rt and "analyst" in rt:
            traversed_edges.add(("coder_agent", "analyst_agent"))

        if "coder" in rt and "reporter" in rt and "analyst" not in rt:
            traversed_edges.add(("coder_agent", "reporter_agent"))

        if "analyst" in rt and "reporter" in rt:
            traversed_edges.add(("analyst_agent", "reporter_agent"))

    edges = []
    for edge_def in _COMMUNICATION_EDGES:
        edge_key = (edge_def["source"], edge_def["target"])
        edges.append({
            **edge_def,
            "traversed": edge_key in traversed_edges,
        })

    # Adjacency list
    adjacency_list = {
        "planner_agent": ["coder_agent"],
        "coder_agent": ["analyst_agent", "reporter_agent"],
        "analyst_agent": ["reporter_agent"],
        "reporter_agent": [],
    }

    return {
        "entry_point": "planner_agent",
        "terminal_agents": ["reporter_agent"],
        "total_edges": len(edges),
        "edges": edges,
        "adjacency_list": adjacency_list,
    }

# Legacy dicts for backward compatibility
TOOL_REGISTRY = {tool.name: tool for tool in ALL_TOOLS}
COMMUNICATION_GRAPH = {
    "planner_agent": ["coder_agent"],
    "coder_agent": ["analyst_agent", "reporter_agent"],
    "analyst_agent": ["reporter_agent"],
    "reporter_agent": [],
}
