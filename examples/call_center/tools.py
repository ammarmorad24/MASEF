"""
Call Center Tools
=================
Tool definitions for the call center agents.

Each tool is a self-contained function decorated with @tool.
Tools are bound to specific agents in agents.py.
"""

import sqlite3
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchResults

from examples.call_center.database import DB_PATH


@tool
def query_database(query: str) -> str:
    """
    Execute a SQL query against the call center database.
    
    Use this to look up:
    - User information (users table: id, name, email, plan_type)
    - Transaction status (transactions table: id, user_id, amount, status, description, created_at)
    
    Examples:
    - Find transaction: SELECT * FROM transactions WHERE id = 881
    - Find user: SELECT * FROM users WHERE id = 1
    - Join tables: SELECT u.name, t.* FROM transactions t JOIN users u ON t.user_id = u.id WHERE t.id = 881
    
    Args:
        query: A valid SQL SELECT query
        
    Returns:
        Query results as formatted text, or error message
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute(query)
        results = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description]
        conn.close()
        
        if not results:
            return "No records found matching your query."
        
        # Format as readable table
        output = f"Columns: {', '.join(columns)}\n"
        output += "-" * 50 + "\n"
        for row in results:
            output += " | ".join(str(val) for val in row) + "\n"
        
        return output
        
    except sqlite3.Error as e:
        return f"Database error: {str(e)}"
    except Exception as e:
        return f"Error executing query: {str(e)}"


@tool
def search_web(query: str) -> str:
    """
    Search the web for technical documentation and troubleshooting guides.
    
    Use this when helping with:
    - Error messages and stack traces
    - Bug reports and known issues
    - How-to questions about features
    - Documentation lookups
    
    Args:
        query: Search query for technical information
        
    Returns:
        Search results with relevant snippets
    """
    try:
        search = DuckDuckGoSearchResults()
        results = search.run(query)
        return results if results else "No search results found. Try a different query."
    except Exception as e:
        return f"Search error: {str(e)}. Try rephrasing your query."


# Tool registry for easy access
BILLING_TOOLS = [query_database]
TECH_SUPPORT_TOOLS = [search_web]
ALL_TOOLS = BILLING_TOOLS + TECH_SUPPORT_TOOLS
