"""
Call Center Agents
==================
Agent definitions with prompts and tool bindings.

Each agent is a function that creates a graph node.
Agents use the shared LLM from core/llm.py.
"""

from langchain_core.messages import SystemMessage, AIMessage
from langchain_openai import ChatOpenAI

from examples.call_center.state import CallCenterState
from examples.call_center.tools import query_database, search_web


# =============================================================================
# System Prompts
# =============================================================================

TRIAGE_PROMPT = """You are a Triage Agent for a customer support center.
Your job is to analyze the customer's message and classify their intent.

Classification rules:
- BILLING: payments, refunds, transactions, subscriptions, charges, invoices, billing issues
- TECH_SUPPORT: errors, bugs, crashes, how-to questions, technical problems, feature requests

You MUST respond with ONLY one word: either "BILLING" or "TECH_SUPPORT".
Do not provide any explanation or additional text."""


BILLING_PROMPT = """You are a Billing Support Agent for a customer support center.
You have access to a database with customer and transaction information.

Available tables:
- users (id, name, email, plan_type)  
- transactions (id, user_id, amount, status, description, created_at)

When helping customers:
1. Use the query_database tool to look up relevant information
2. Provide clear, helpful responses based on the data
3. Be empathetic, especially for failed transactions

Common queries:
- Transaction lookup: SELECT * FROM transactions WHERE id = <id>
- User info: SELECT * FROM users WHERE id = <user_id>
- Full details: SELECT u.name, u.email, t.* FROM transactions t JOIN users u ON t.user_id = u.id WHERE t.id = <id>

Always verify information before making claims."""


TECH_SUPPORT_PROMPT = """You are a Technical Support Agent for a customer support center.
You have access to web search to find documentation and troubleshooting guides.

When helping customers:
1. Understand the technical problem clearly
2. Use the search_web tool to find relevant solutions
3. Provide step-by-step instructions when applicable
4. Escalate if the issue is beyond your scope

Be patient and thorough in your explanations."""


# =============================================================================
# Agent Node Factories
# =============================================================================

def create_triage_agent(llm: ChatOpenAI):
    """
    Create the Triage Agent node.
    
    Classifies customer intent and sets next_action.
    """
    def triage_node(state: CallCenterState) -> dict:
        messages = [SystemMessage(content=TRIAGE_PROMPT)] + state["messages"]
        response = llm.invoke(messages)
        
        # Parse classification
        content = response.content.strip().upper()
        if "BILLING" in content:
            next_action = "billing"
        elif "TECH" in content:
            next_action = "tech_support"
        else:
            # Default to tech support for unclear cases
            next_action = "tech_support"
        
        return {
            "messages": [AIMessage(content=f"[Triage] Routing to: {next_action}")],
            "next_action": next_action
        }
    
    return triage_node


def create_billing_agent(llm: ChatOpenAI):
    """
    Create the Billing Agent node with database tool.
    """
    llm_with_tools = llm.bind_tools([query_database])
    
    def billing_node(state: CallCenterState) -> dict:
        messages = [SystemMessage(content=BILLING_PROMPT)] + state["messages"]
        response = llm_with_tools.invoke(messages)
        
        # Determine next action based on tool calls
        next_action = "end"
        if hasattr(response, 'tool_calls') and response.tool_calls:
            next_action = "process_billing_tools"
        
        return {
            "messages": [response],
            "next_action": next_action
        }
    
    return billing_node


def create_tech_support_agent(llm: ChatOpenAI):
    """
    Create the Tech Support Agent node with search tool.
    """
    llm_with_tools = llm.bind_tools([search_web])
    
    def tech_support_node(state: CallCenterState) -> dict:
        messages = [SystemMessage(content=TECH_SUPPORT_PROMPT)] + state["messages"]
        response = llm_with_tools.invoke(messages)
        
        # Determine next action based on tool calls
        next_action = "end"
        if hasattr(response, 'tool_calls') and response.tool_calls:
            next_action = "process_tech_tools"
        
        return {
            "messages": [response],
            "next_action": next_action
        }
    
    return tech_support_node
