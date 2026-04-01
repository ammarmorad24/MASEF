"""
Consensus Council Tools
=======================
Tool definitions for the council peer agents.

Each tool is a self-contained function decorated with @tool.
Tools are bound to specific agents in agents.py:
    - search_web          → Evidence Analyst
    - query_deliberation  → Evidence Analyst
    - save_deliberation   → Consensus Synthesiser
"""

import json
import sqlite3
from datetime import datetime

from crewai.tools import tool
from duckduckgo_search import DDGS

from examples.consensus_council.database import DB_PATH


# =============================================================================
# Search Tool  (Evidence Analyst)
# =============================================================================

@tool
def search_web(query: str) -> str:
    """
    Search the web for evidence, research, benchmarks, and expert opinions
    relevant to the council's current deliberation topic.

    Use this to:
    - Retrieve industry benchmarks and statistics
    - Find case studies of similar decisions made by other organisations
    - Look up authoritative expert opinions on the topic
    - Verify factual claims made by peer agents during debate

    Args:
        query: A focused search query, ideally 5–15 words.
               Example: "microservices migration success rate enterprise 2023"

    Returns:
        Up to 5 summarised search snippets with source titles and URLs,
        or an error message if the search fails.
    """
    try:
        results = []
        with DDGS() as ddgs:
            for hit in ddgs.text(query, max_results=5):
                title   = hit.get("title", "No title")
                snippet = hit.get("body", "No snippet available")
                url     = hit.get("href", "")
                results.append(f"[{title}]\n{snippet}\nSource: {url}")

        if not results:
            return "No search results found. Try rephrasing the query."

        return "\n\n" + ("\n" + "-" * 60 + "\n").join(results)

    except Exception as e:
        return f"Search error: {str(e)}. Try rephrasing the query."


# =============================================================================
# Query Tool  (Evidence Analyst)
# =============================================================================

@tool
def query_deliberation(topic_keyword: str) -> str:
    """
    Query the deliberation database for past council sessions whose topics
    contain the given keyword.

    Use this to:
    - Surface precedents — how similar topics were decided before
    - Retrieve the consensus reached in related past sessions
    - Identify recurring risks or opportunities the council has noted before

    Args:
        topic_keyword: A word or short phrase that may appear in a past
                       session's topic.
                       Example: "microservices"  or  "market expansion"

    Returns:
        A formatted list of matching past sessions (topic, verdict summary,
        date), or a message indicating no matches were found.
    """
    try:
        conn   = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT session_id, topic, final_consensus, rounds_completed, created_at
            FROM   deliberations
            WHERE  LOWER(topic) LIKE LOWER(?)
            ORDER  BY created_at DESC
            LIMIT  5
            """,
            (f"%{topic_keyword}%",),
        )
        rows = cursor.fetchall()
        conn.close()

        if not rows:
            return f"No past deliberations found matching '{topic_keyword}'."

        output  = f"Past sessions matching '{topic_keyword}':\n"
        output += "=" * 60 + "\n"
        for row in rows:
            session_id, topic, consensus, rounds, created_at = row
            output += (
                f"Session  : {session_id}\n"
                f"Topic    : {topic}\n"
                f"Verdict  : {consensus[:200]}{'…' if len(consensus) > 200 else ''}\n"
                f"Rounds   : {rounds}\n"
                f"Date     : {created_at}\n"
                + "-" * 60 + "\n"
            )
        return output

    except sqlite3.Error as e:
        return f"Database error: {str(e)}"
    except Exception as e:
        return f"Error querying deliberations: {str(e)}"


# =============================================================================
# Save Tool  (Consensus Synthesiser)
# =============================================================================

@tool
def save_deliberation(
    session_id: str,
    topic: str,
    final_consensus: str,
    agent_positions: str,
    rounds_completed: int,
) -> str:
    """
    Persist the completed deliberation result to the SQLite database.

    Call this ONCE, at the very end of the consensus step, after the final
    verdict has been composed.  Do not call it during debate rounds.

    Args:
        session_id      : Unique session identifier (from state).
        topic           : The topic that was deliberated.
        final_consensus : The full verdict text produced by the consensus step.
        agent_positions : JSON-serialised dict mapping each agent name to its
                          final position string.
                          Example: '{"optimist": "...", "pessimist": "..."}'
        rounds_completed: Number of full debate rounds that ran before consensus.

    Returns:
        Confirmation message with the saved record's row ID, or an error message.
    """
    try:
        # Validate agent_positions is parseable JSON before storing
        if isinstance(agent_positions, str):
            json.loads(agent_positions)   # raises ValueError if malformed
        else:
            agent_positions = json.dumps(agent_positions)

        conn   = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()

        cursor.execute(
            """
            INSERT INTO deliberations
                (session_id, topic, final_consensus, agent_positions,
                 rounds_completed, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                topic,
                final_consensus,
                agent_positions,
                rounds_completed,
                datetime.utcnow().isoformat(),
            ),
        )
        conn.commit()
        row_id = cursor.lastrowid
        conn.close()

        return (
            f"Deliberation saved successfully.\n"
            f"Record ID : {row_id}\n"
            f"Session   : {session_id}\n"
            f"Topic     : {topic}\n"
            f"Rounds    : {rounds_completed}"
        )

    except json.JSONDecodeError as e:
        return f"Invalid agent_positions JSON: {str(e)}"
    except sqlite3.IntegrityError:
        return f"Session '{session_id}' already exists in the database."
    except sqlite3.Error as e:
        return f"Database error: {str(e)}"
    except Exception as e:
        return f"Error saving deliberation: {str(e)}"


# =============================================================================
# Tool registries  (mirrors call_center's BILLING_TOOLS / TECH_SUPPORT_TOOLS)
# =============================================================================

ANALYST_TOOLS   = [search_web, query_deliberation]   # Evidence Analyst
CONSENSUS_TOOLS = [save_deliberation]                  # Consensus Synthesiser
ALL_TOOLS       = ANALYST_TOOLS + CONSENSUS_TOOLS