"""
Research Team Graph
====================
LangGraph workflow definition for the research team MAS.

Architecture:
    START -> Orchestrator -> [Researcher 1 | Researcher 2] (parallel)
          -> Writer -> Critic -> (loop if score < 8) -> DB Saver -> END

Note: Researchers and DB Saver run their own internal tool-use loops
so we don't need external ToolNode nodes. This avoids message corruption
from the shared add_messages reducer during parallel execution.
"""

from typing import Literal, Optional, List

from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, END, START
from langgraph.types import Send

from core.llm import get_llm, LLMConfig
from opentelemetry import context as otel_context
from tracing import get_tracer

from examples.research_team.state import ResearchTeamState
from examples.research_team.agents import (
    create_orchestrator_agent,
    create_researcher_agent,
    create_writer_agent,
    create_critic_agent,
    create_db_saver_agent,
    set_parent_context,
)


def build_graph(llm_config: Optional[LLMConfig] = None):
    """
    Build the research team LangGraph workflow.

    Architecture:
        START -> orchestrator -> (fan-out) [researcher_1 | researcher_2]
             -> writer -> critic -> (loop / db_saver) -> END

    Researchers and DB Saver handle their own tool execution internally
    (isolated message lists), so no external ToolNode nodes are needed.

    Args:
        llm_config: Optional LLM configuration

    Returns:
        Compiled LangGraph
    """
    llm = get_llm(llm_config)

    orchestrator = create_orchestrator_agent(llm)
    researcher_1 = create_researcher_agent(llm, agent_id=1)
    researcher_2 = create_researcher_agent(llm, agent_id=2)
    writer = create_writer_agent(llm)
    critic = create_critic_agent(llm)
    db_saver = create_db_saver_agent(llm)

    workflow = StateGraph(ResearchTeamState)

    workflow.add_node("orchestrator", orchestrator)
    workflow.add_node("researcher_1", researcher_1)
    workflow.add_node("researcher_2", researcher_2)
    workflow.add_node("writer", writer)
    workflow.add_node("critic", critic)
    workflow.add_node("db_saver", db_saver)

    workflow.set_entry_point("orchestrator")

    def fan_out_to_researchers(state: ResearchTeamState) -> list:
        return [
            Send("researcher_1", state),
            Send("researcher_2", state),
        ]

    workflow.add_conditional_edges(
        "orchestrator",
        fan_out_to_researchers,
        ["researcher_1", "researcher_2"],
    )

    workflow.add_edge("researcher_1", "writer")
    workflow.add_edge("researcher_2", "writer")
    workflow.add_edge("writer", "critic")

    def route_after_critic(state: ResearchTeamState) -> Literal["writer", "db_saver"]:
        # Exit if approved OR if we've reached the revision limit (3)
        if state.get("approved", False) or state.get("revision_count", 0) >= 3:
            return "db_saver"
        return "writer"

    workflow.add_conditional_edges(
        "critic",
        route_after_critic,
        {"writer": "writer", "db_saver": "db_saver"},
    )

    workflow.add_edge("db_saver", END)

    return workflow.compile()


def execute_research(
    query: str,
    session_id: str = "default",
    llm_config: Optional[LLMConfig] = None,
) -> dict:
    """
    Execute a research query through the research team workflow.
    """
    tracer = get_tracer(__name__)

    with tracer.start_as_current_span("research_team_query") as span:
        span.set_attribute("session.id", session_id)
        span.set_attribute("input.value", query)

        graph = build_graph(llm_config)

        # Store OTel context so agent nodes (including parallel Send)
        # can attach their child spans under this parent trace.
        set_parent_context(otel_context.get_current())

        initial_state = {
            "messages": [HumanMessage(content=query)],
            "research_topic": query,
            "sub_topics": [],
            "research_findings": {},
            "draft": "",
            "critique": "",
            "score": 0,
            "revision_count": 0,
            "approved": False,
            "next_action": "orchestrate",
            "session_id": session_id,
        }

        config = {"configurable": {"thread_id": session_id}}
        final_state = graph.invoke(initial_state, config)

        final_response = final_state.get("draft", "")
        score = final_state.get("score", 0)
        revision_count = final_state.get("revision_count", 0)

        route_taken = "orchestrator -> researchers (parallel)"
        if revision_count > 0:
            route_taken += f" -> (writer -> critic) (x{revision_count + 1})"
        else:
            route_taken += " -> writer -> critic"
        route_taken += " -> db_saver"

        span.set_attribute("output.value", str(final_response) if final_response else "")
        span.set_attribute("route.taken", route_taken)
        span.set_attribute("research.score", score)
        span.set_attribute("research.revisions", revision_count)

        return {
            "messages": final_state["messages"],
            "final_response": final_response,
            "draft": final_state.get("draft", ""),
            "score": score,
            "revision_count": revision_count,
            "route_taken": route_taken,
            "session_id": session_id,
        }
