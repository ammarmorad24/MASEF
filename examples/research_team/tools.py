"""
Research Team Tools
====================
Tool definitions for the research team agents.

Each tool is a self-contained function decorated with @tool.
Tools are bound to specific agents in agents.py.
"""

from langchain_core.tools import tool

# Note: DuckDuckGoSearchRun/Results requires the `ddgs` package.
try:
    from langchain_community.tools import DuckDuckGoSearchResults
    HAS_DDGS = True
except ImportError:
    HAS_DDGS = False

from examples.research_team.database import DB_PATH, save_to_db, query_db

@tool
def search_web(query: str) -> str:
    """
    Search the web for research material on a given topic.

    Use this to find:
    - Academic papers and summaries
    - Technical articles and blog posts
    - News and recent developments
    - Definitions and explanations

    Args:
        query: Search query for research material

    Returns:
        Search results with relevant snippets
    """
    if not HAS_DDGS:
        # Fallback mocking if ddgs is missing to prevent total failure
        return f"[Mock Search] Could not import ddgs package. Mock result for '{query}': AI and quantum computing are rapidly advancing fields with significant implications for cryptography and cybersecurity."
        
    try:
        # Use SearchResults for better multi-snippet output
        search = DuckDuckGoSearchResults()
        results = search.run(query)
        return results if results else "No search results found. Try a different query."
    except Exception as e:
        return f"Search error: {str(e)}. Try rephrasing your query."

@tool
def save_research(topic: str, sub_topics: str, content: str, score: int = 0, revision_count: int = 0) -> str:
    """
    Save a completed research paper to the database.

    Use this ONLY when the critic has approved the research (score >= 8).

    Args:
        topic: The main research topic
        sub_topics: Comma-separated list of sub-topics researched
        content: The full final research article
        score: The critic's quality score (1-10)
        revision_count: Number of revision cycles it took

    Returns:
        Confirmation message with the saved paper ID
    """
    try:
        paper_id = save_to_db(topic, sub_topics, content, score, revision_count)
        return f"[OK] Research paper saved successfully! Paper ID: #{paper_id}"
    except Exception as e:
        return f"[ERROR] Error saving research: {str(e)}"

@tool
def query_research(search_term: str) -> str:
    """
    Search the research database for previously saved papers.

    Use this to find past research on a topic.

    Args:
        search_term: Keyword to search in topic and content

    Returns:
        List of matching research papers with previews
    """
    try:
        return query_db(search_term)
    except Exception as e:
        return f"[ERROR] Error querying database: {str(e)}"

# Tool registries for easy access
RESEARCHER_TOOLS = [search_web]
DB_SAVER_TOOLS = [save_research]
QUERY_TOOLS = [query_research]
ALL_TOOLS = RESEARCHER_TOOLS + DB_SAVER_TOOLS + QUERY_TOOLS
