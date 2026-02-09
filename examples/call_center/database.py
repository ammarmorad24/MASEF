"""
Call Center Database
====================
SQLite database setup with dummy data for billing queries.
"""

import sqlite3
from pathlib import Path
from typing import Optional

# Database path (relative to working directory)
DB_PATH = "call_center.db"


def setup_database(db_path: Optional[str] = None) -> str:
    """
    Create and populate the SQLite database.
    
    Args:
        db_path: Custom database path (uses default if None)
        
    Returns:
        Path to the created database
    """
    path = db_path or DB_PATH
    conn = sqlite3.connect(path)
    cursor = conn.cursor()
    
    # Create users table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT NOT NULL,
            plan_type TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # Create transactions table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL,
            amount REAL NOT NULL,
            status TEXT NOT NULL,
            description TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)
    
    # Check if data exists
    cursor.execute("SELECT COUNT(*) FROM users")
    if cursor.fetchone()[0] == 0:
        # Insert dummy users
        users = [
            (1, "Alice Johnson", "alice@example.com", "Premium"),
            (2, "Bob Smith", "bob@example.com", "Basic"),
            (3, "Carol White", "carol@example.com", "Enterprise"),
            (4, "David Brown", "david@example.com", "Premium"),
        ]
        cursor.executemany(
            "INSERT INTO users (id, name, email, plan_type) VALUES (?, ?, ?, ?)",
            users
        )
        
        # Insert dummy transactions
        transactions = [
            (881, 1, 99.99, "FAILED", "Monthly subscription renewal", "2026-02-01 10:30:00"),
            (882, 1, 49.99, "COMPLETED", "Add-on purchase", "2026-02-03 14:15:00"),
            (883, 2, 29.99, "PENDING", "Plan upgrade", "2026-02-05 09:00:00"),
            (884, 3, 299.99, "COMPLETED", "Enterprise license", "2026-02-06 16:45:00"),
            (885, 4, 99.99, "REFUNDED", "Duplicate charge refund", "2026-02-07 11:20:00"),
        ]
        cursor.executemany(
            "INSERT INTO transactions (id, user_id, amount, status, description, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            transactions
        )
        
        conn.commit()
        print(f"[Database] Created and populated: {path}")
    else:
        print(f"[Database] Using existing: {path}")
    
    conn.close()
    return path


def get_db_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Get a database connection."""
    return sqlite3.connect(db_path or DB_PATH)
