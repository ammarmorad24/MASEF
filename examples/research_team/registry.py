"""
Research Team Registry
=======================
Agent and tool registries for the MAS Evaluation Framework.
"""

from examples.research_team.tools import ALL_TOOLS
from examples.research_team.agents import (
    create_orchestrator_agent,
    create_researcher_agent,
    create_writer_agent,
    create_critic_agent,
    create_db_saver_agent
)

# Tool registry
TOOL_REGISTRY = {tool.name: tool for tool in ALL_TOOLS}

# Agent registry
AGENT_REGISTRY = {
    "orchestrator_agent": create_orchestrator_agent,
    "researcher_1_agent": create_researcher_agent,
    "researcher_2_agent": create_researcher_agent,
    "writer_agent": create_writer_agent,
    "critic_agent": create_critic_agent,
    "db_saver_agent": create_db_saver_agent
}

# Communication graph
# Since LangGraph defines the flow, this is just for visualization/metrics
COMMUNICATION_GRAPH = {
    "orchestrator_agent": ["researcher_1_agent", "researcher_2_agent"],
    "researcher_1_agent": ["writer_agent"],
    "researcher_2_agent": ["writer_agent"],
    "writer_agent": ["critic_agent"],
    "critic_agent": ["writer_agent", "db_saver_agent"],
    "db_saver_agent": []
}
