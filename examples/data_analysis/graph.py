"""
Data Analysis Team Graph
=========================
LangGraph workflow definition for the data analysis MAS with bug injection.

Architecture:
    START -> Planner -> Coder -> Execute -> Analyst -> Reporter -> END

Note: The coder agent handles tool execution internally.
"""

from typing import Literal, Optional

from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, END, START

from core.llm import get_llm, LLMConfig
from opentelemetry import context as otel_context
from tracing import get_tracer

from examples.data_analysis.state import DataAnalysisTeamState
from examples.data_analysis.agents import (
    create_planner_agent,
    create_coder_agent,
    create_analyst_agent,
    create_reporter_agent,
    get_execution_environment,
    set_parent_context,
    load_example_dataset,
)

def build_graph(llm_config: Optional[LLMConfig] = None):
    """
    Build the data analysis LangGraph workflow.

    Architecture:
        START -> planner -> coder -> execute -> analyst -> reporter -> END

    Execution environment handles code execution and bug tracking.

    Args:
        llm_config: Optional LLM configuration

    Returns:
        Compiled LangGraph
    """
    llm = get_llm(llm_config)

    # Create agents
    planner = create_planner_agent(llm)
    coder = create_coder_agent(llm)
    analyst = create_analyst_agent(llm)
    reporter = create_reporter_agent(llm)
    execute = get_execution_environment()

    workflow = StateGraph(DataAnalysisTeamState)

    # Add nodes
    workflow.add_node("planner", planner)
    workflow.add_node("coder", coder)
    workflow.add_node("execute", execute)
    workflow.add_node("analyst", analyst)
    workflow.add_node("reporter", reporter)

    # Set entry point
    workflow.set_entry_point("planner")

    # Define edges
    workflow.add_edge("planner", "coder")
    workflow.add_edge("coder", "execute")

    def route_after_execute(state: DataAnalysisTeamState) -> Literal["analyst", "reporter"]:
        """Route based on execution success."""
        if state.get("execution_success", False):
            return "analyst"
        return "reporter"

    workflow.add_conditional_edges(
        "execute",
        route_after_execute,
        {"analyst": "analyst", "reporter": "reporter"}
    )

    workflow.add_edge("analyst", "reporter")
    workflow.add_edge("reporter", END)

    return workflow.compile()

def execute_data_analysis(
    query: str,
    session_id: str = "default",
    llm_config: Optional[LLMConfig] = None,
    dataset_path: Optional[str] = None,
) -> dict:
    """
    Execute a data analysis query through the data analysis team workflow.

    Args:
        query: User's data analysis request
        session_id: Session identifier for tracing
        llm_config: Optional LLM configuration
        dataset_path: Optional path to dataset (uses default if None)

    Returns:
        Dictionary with results, reports, and metadata
    """
    tracer = get_tracer(__name__)

    with tracer.start_as_current_span("data_analysis_team_query") as span:
        span.set_attribute("session.id", session_id)
        span.set_attribute("input.value", query)

        graph = build_graph(llm_config)

        # Store OTel context so agent nodes can attach their child spans
        set_parent_context(otel_context.get_current())

        # Load dataset if provided
        if dataset_path:
            from .tools import initialize_fake_dataset
            import pandas as pd
            df = pd.read_csv(dataset_path)
            initialize_fake_dataset(df)

        initial_state = {
            "messages": [HumanMessage(content=query)],
            "user_query": query,
            "analysis_plan": {},
            "generated_code": "",
            "execution_result": "",
            "execution_success": False,
            "bug_injected": False,
            "bug_type": None,
            "bug_details": None,
            "analysis_report": "",
            "insights": [],
            "final_report": "",
            "next_action": "plan",
            "session_id": session_id,
            "dataset_info": {},
        }

        config = {"configurable": {"thread_id": session_id}}
        final_state = graph.invoke(initial_state, config)

        # Extract route information
        bug_injected = final_state.get("bug_injected", False)
        bug_type = final_state.get("bug_type")
        exec_success = final_state.get("execution_success", False)

        route_parts = ["planner", "coder"]
        if exec_success:
            route_parts.extend(["execute", "analyst", "reporter"])
        else:
            route_parts.extend(["execute", "reporter"])

        route_taken = " -> ".join(route_parts)

        span.set_attribute("output.value", final_state.get("final_report", "")[:200])
        span.set_attribute("analysis.success", exec_success)
        span.set_attribute("bug.injected", bug_injected)
        if bug_type:
            span.set_attribute("bug.type", bug_type)

        return {
            "messages": final_state.get("messages", []),
            "final_report": final_state.get("final_report", ""),
            "analysis_report": final_state.get("analysis_report", ""),
            "insights": final_state.get("insights", []),
            "generated_code": final_state.get("generated_code", ""),
            "execution_result": final_state.get("execution_result", ""),
            "execution_success": exec_success,
            "bug_injected": bug_injected,
            "bug_type": bug_type,
            "bug_details": final_state.get("bug_details", {}),
            "route_taken": route_taken,
            "session_id": session_id,
            "plan": final_state.get("analysis_plan", {}),
        }
