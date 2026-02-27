import sqlite3
import os
from typing import List

DB_PATH = os.path.join(os.path.dirname(__file__), "research.db")

def init_db():
    """Initialize the research database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS research_papers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            topic TEXT NOT NULL,
            sub_topics TEXT,
            content TEXT NOT NULL,
            score INTEGER,
            revision_count INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

def save_to_db(topic: str, sub_topics: str, content: str, score: int, revision_count: int) -> int:
    """Save a research paper to the database and return its ID."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO research_papers (topic, sub_topics, content, score, revision_count)
        VALUES (?, ?, ?, ?, ?)
    ''', (topic, sub_topics, content, score, revision_count))
    paper_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return paper_id

def query_db(search_term: str) -> str:
    """Query the database for research papers matching a search term."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT id, topic, score, created_at FROM research_papers
        WHERE topic LIKE ? OR sub_topics LIKE ? OR content LIKE ?
        ORDER BY created_at DESC LIMIT 5
    ''', (f'%{search_term}%', f'%{search_term}%', f'%{search_term}%'))
    
    results = cursor.fetchall()
    conn.close()
    
    if not results:
        return "No matching research found in the database."
        
    formatted = "Recent Matching Research:\n"
    for row in results:
        formatted += f"- ID: #{row[0]} | Topic: {row[1]} | Score: {row[2]}/10 | Date: {row[3]}\n"
    return formatted
