"""
Call Center Graph
=================
LangGraph workflow definition for the call center MAS.

This module builds the state graph and provides the main entry point.
"""

from typing import Literal, Optional

from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

from core.llm import get_llm, LLMConfig
from tracing import get_tracer, trace_context

from examples.call_center.state import CallCenterState
from examples.call_center.agents import (
    create_triage_agent,
    create_billing_agent,
    create_tech_support_agent,
)
from examples.call_center.tools import query_database, search_web


def build_graph(llm_config: Optional[LLMConfig] = None):
    """
    Build the call center LangGraph workflow.
    
    Architecture:
        START → Triage → [Billing | Tech Support] → Tools → Agent → END
    
    Args:
        llm_config: Optional LLM configuration (uses OpenRouter defaults if None)
        
    Returns:
        Compiled LangGraph
    """
    # Get LLM
    llm = get_llm(llm_config)
    
    # Create agent nodes
    triage_agent = create_triage_agent(llm)
    billing_agent = create_billing_agent(llm)
    tech_support_agent = create_tech_support_agent(llm)
    
    # Create tool nodes
    billing_tools = ToolNode([query_database])
    tech_tools = ToolNode([search_web])
    
    # Build graph
    workflow = StateGraph(CallCenterState)
    
    # Add nodes
    workflow.add_node("triage", triage_agent)
    workflow.add_node("billing", billing_agent)
    workflow.add_node("tech_support", tech_support_agent)
    workflow.add_node("billing_tools", billing_tools)
    workflow.add_node("tech_tools", tech_tools)
    
    # Routing functions
    def route_from_triage(state: CallCenterState) -> Literal["billing", "tech_support"]:
        return state["next_action"]
    
    def route_after_billing(state: CallCenterState) -> Literal["billing_tools", "end"]:
        last_msg = state["messages"][-1]
        if hasattr(last_msg, 'tool_calls') and last_msg.tool_calls:
            return "billing_tools"
        return "end"
    
    def route_after_tech(state: CallCenterState) -> Literal["tech_tools", "end"]:
        last_msg = state["messages"][-1]
        if hasattr(last_msg, 'tool_calls') and last_msg.tool_calls:
            return "tech_tools"
        return "end"
    
    # Set entry point
    workflow.set_entry_point("triage")
    
    # Add conditional edges
    workflow.add_conditional_edges(
        "triage",
        route_from_triage,
        {"billing": "billing", "tech_support": "tech_support"}
    )
    
    workflow.add_conditional_edges(
        "billing",
        route_after_billing,
        {"billing_tools": "billing_tools", "end": END}
    )
    
    workflow.add_conditional_edges(
        "tech_support",
        route_after_tech,
        {"tech_tools": "tech_tools", "end": END}
    )
    
    # Tool execution returns to agent
    workflow.add_edge("billing_tools", "billing")
    workflow.add_edge("tech_tools", "tech_support")
    
    return workflow.compile()


def execute_query(
    query: str,
    session_id: str = "default",
    llm_config: Optional[LLMConfig] = None,
) -> dict:
    """
    Execute a customer query through the call center workflow.
    
    Args:
        query: Customer's question
        session_id: Session identifier for tracing
        llm_config: Optional LLM configuration
        
    Returns:
        dict with:
            - messages: Full conversation history
            - final_response: Last agent response text
            - route_taken: Which agent handled the query
            - session_id: Session identifier
    """
    tracer = get_tracer(__name__)
    
    with tracer.start_as_current_span("call_center_query") as span:
        # Add custom attributes
        span.set_attribute("session.id", session_id)
        span.set_attribute("input.value", query)
        
        # Build and execute graph
        graph = build_graph(llm_config)
        
        initial_state = {
            "messages": [HumanMessage(content=query)],
            "customer_id": None,
            "next_action": "triage",
            "session_id": session_id,
        }
        
        config = {"configurable": {"thread_id": session_id}}
        final_state = graph.invoke(initial_state, config)
        
        # Extract results
        final_response = ""
        route_taken = "unknown"
        
        for msg in final_state["messages"]:
            if isinstance(msg, AIMessage):
                if "[Triage]" in msg.content:
                    route_taken = msg.content.split(": ")[-1]
                elif msg.content and not getattr(msg, 'tool_calls', None):
                    final_response = msg.content
        
        span.set_attribute("output.value", final_response)
        span.set_attribute("route.taken", route_taken)
        
        return {
            "messages": final_state["messages"],
            "final_response": final_response,
            "route_taken": route_taken,
            "session_id": session_id,
        }
