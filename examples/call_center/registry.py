"""
Call Center Registry
====================
Introspects agents and tools to build metadata registries
that get embedded in the trace output for evaluation.

This module dynamically extracts agent/tool definitions from
the existing source files (agents.py, tools.py) so the trace
includes a complete picture of what was available — not just
what was used.
"""

from typing import Dict, List, Any, Optional

from examples.call_center.agents import (
    TRIAGE_PROMPT,
    BILLING_PROMPT,
    TECH_SUPPORT_PROMPT,
)
from examples.call_center.tools import (
    query_database,
    search_web,
    ALL_TOOLS,
    BILLING_TOOLS,
    TECH_SUPPORT_TOOLS,
)


# =============================================================================
# Agent Definitions (static metadata)
# =============================================================================

_AGENT_DEFINITIONS = [
    {
        "agent_name": "triage_agent",
        "description": "Classifies customer intent and routes to specialist agents (billing or tech support)",
        "system_prompt": TRIAGE_PROMPT,
        "tools_bound": [],
        "node_name": "triage",
        "factory_function": "create_triage_agent",
        "can_communicate_with": ["billing_agent", "tech_support_agent"],
    },
    {
        "agent_name": "billing_agent",
        "description": "Handles billing and payment queries with SQL database access",
        "system_prompt": BILLING_PROMPT,
        "tools_bound": [t.name for t in BILLING_TOOLS],
        "node_name": "billing",
        "factory_function": "create_billing_agent",
        "can_communicate_with": [],
    },
    {
        "agent_name": "tech_support_agent",
        "description": "Handles technical issues and troubleshooting with web search access",
        "system_prompt": TECH_SUPPORT_PROMPT,
        "tools_bound": [t.name for t in TECH_SUPPORT_TOOLS],
        "node_name": "tech_support",
        "factory_function": "create_tech_support_agent",
        "can_communicate_with": [],
    },
]


# =============================================================================
# Participation Detection
# =============================================================================

def _detect_agent_participation(route_taken: Optional[str]) -> Dict[str, bool]:
    """
    Determine which agents participated based on the route taken.
    
    Triage always participates (it's the entry point).
    The specialist agent is determined by the route.
    
    Args:
        route_taken: The route from the execution result (e.g. "billing", "tech_support")
        
    Returns:
        Dict mapping agent_name -> participated (bool)
    """
    participation = {
        "triage_agent": True,  # Always participates
        "billing_agent": False,
        "tech_support_agent": False,
    }
    
    if route_taken:
        route_lower = route_taken.lower().strip()
        if "billing" in route_lower:
            participation["billing_agent"] = True
        elif "tech" in route_lower:
            participation["tech_support_agent"] = True
    
    return participation


def _count_tool_invocations(messages: list) -> Dict[str, int]:
    """
    Count how many times each tool was invoked by inspecting the message history.
    
    Args:
        messages: The full message history from the execution result
        
    Returns:
        Dict mapping tool_name -> invocation count
    """
    counts: Dict[str, int] = {}
    
    for msg in messages:
        # ToolMessages have a name attribute with the tool name
        msg_type = getattr(msg, "type", None)
        if msg_type == "tool":
            tool_name = getattr(msg, "name", None)
            if tool_name:
                counts[tool_name] = counts.get(tool_name, 0) + 1
    
    return counts


# =============================================================================
# Registry Builders
# =============================================================================

def build_agents_registry(
    route_taken: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build the agents registry dict for trace embedding.
    
    Args:
        route_taken: Route from execution result (to determine participation)
        
    Returns:
        Complete agents registry dict ready for JSON serialization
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
        "framework_name": "call_center",
        "total_agents": len(agents),
        "agents": agents,
    }


def _extract_tool_schema(tool) -> Dict[str, Any]:
    """
    Extract the JSON Schema for a LangChain tool's parameters.
    
    Args:
        tool: A LangChain @tool decorated function
        
    Returns:
        JSON Schema dict describing the tool's input parameters
    """
    try:
        # LangChain tools expose their schema via args_schema or input_schema
        if hasattr(tool, 'args_schema') and tool.args_schema is not None:
            schema = tool.args_schema.schema()
            return {
                "type": schema.get("type", "object"),
                "properties": schema.get("properties", {}),
                "required": schema.get("required", []),
            }
        elif hasattr(tool, 'input_schema'):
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
    """
    Determine which agents each tool is bound to.
    
    Returns:
        Dict mapping tool_name -> list of agent names
    """
    bindings: Dict[str, List[str]] = {}
    
    for tool in BILLING_TOOLS:
        bindings.setdefault(tool.name, []).append("billing_agent")
    
    for tool in TECH_SUPPORT_TOOLS:
        bindings.setdefault(tool.name, []).append("tech_support_agent")
    
    return bindings


def build_communication_graph(
    route_taken: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build the agent communication graph for trace embedding.
    
    This captures all possible inter-agent communication paths from the
    graph definition, and marks which edges were actually traversed during
    the execution.
    
    Args:
        route_taken: Route from execution result (to determine which edges were used)
        
    Returns:
        Communication graph dict ready for JSON serialization, containing:
        - edges: All possible agent-to-agent communication edges
        - adjacency_list: Agent -> list of reachable agents
        - entry_point: The first agent in the pipeline
        - terminal_agents: Agents that can reach END
    """
    # Define all possible communication edges from the graph
    # Each edge: (source_agent, target_agent, condition_description)
    _COMMUNICATION_EDGES = [
        {
            "source": "triage_agent",
            "target": "billing_agent",
            "condition": "Customer intent classified as BILLING",
            "edge_type": "conditional",
        },
        {
            "source": "triage_agent",
            "target": "tech_support_agent",
            "condition": "Customer intent classified as TECH_SUPPORT",
            "edge_type": "conditional",
        },
    ]
    
    # Determine which edges were actually traversed
    traversed_edges = set()
    if route_taken:
        route_lower = route_taken.lower().strip()
        if "billing" in route_lower:
            traversed_edges.add(("triage_agent", "billing_agent"))
        elif "tech" in route_lower:
            traversed_edges.add(("triage_agent", "tech_support_agent"))
    
    # Annotate edges with traversal info
    edges = []
    for edge_def in _COMMUNICATION_EDGES:
        edge_key = (edge_def["source"], edge_def["target"])
        edges.append({
            **edge_def,
            "traversed": edge_key in traversed_edges,
        })
    
    # Build adjacency list
    adjacency_list: Dict[str, List[str]] = {}
    for defn in _AGENT_DEFINITIONS:
        adjacency_list[defn["agent_name"]] = defn["can_communicate_with"]
    
    return {
        "entry_point": "triage_agent",
        "terminal_agents": ["billing_agent", "tech_support_agent"],
        "total_edges": len(edges),
        "edges": edges,
        "adjacency_list": adjacency_list,
    }


def build_tools_registry(
    messages: Optional[list] = None,
) -> Dict[str, Any]:
    """
    Build the tools registry dict for trace embedding.
    
    Args:
        messages: Message history from execution result (to count invocations)
        
    Returns:
        Complete tools registry dict ready for JSON serialization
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
        "framework_name": "call_center",
        "total_tools": len(tools),
        "tools": tools,
    }
