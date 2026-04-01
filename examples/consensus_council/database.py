"""
Consensus Council Database
==========================
SQLite database setup with seed data for deliberation history.
"""

import sqlite3
from pathlib import Path
from typing import Optional

# Database path (relative to working directory)
DB_PATH = "consensus_council.db"


def setup_database(db_path: Optional[str] = None) -> str:
    """
    Create and populate the SQLite database.

    Creates:
        deliberations  – one row per completed council session

    Args:
        db_path: Custom database path (uses default if None)

    Returns:
        Path to the created / existing database
    """
    path = db_path or DB_PATH
    conn   = sqlite3.connect(path)
    cursor = conn.cursor()

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS deliberations (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id       TEXT    NOT NULL UNIQUE,
            topic            TEXT    NOT NULL,
            final_consensus  TEXT    NOT NULL,
            agent_positions  TEXT    NOT NULL,   -- JSON blob
            rounds_completed INTEGER NOT NULL,
            created_at       TEXT    DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # ------------------------------------------------------------------
    # Seed data  (skipped if table already has rows)
    # ------------------------------------------------------------------
    cursor.execute("SELECT COUNT(*) FROM deliberations")
    if cursor.fetchone()[0] == 0:
        seed = [
            (
                "seed-001",
                "Should we migrate our monolith to microservices?",
                (
                    "RECOMMENDATION: Phased migration over 18 months starting with "
                    "the billing domain. Risk is manageable if a strangler-fig pattern "
                    "is adopted. Do NOT attempt a big-bang rewrite. "
                    "ACTION ITEMS: (1) Audit service boundaries, "
                    "(2) Establish observability stack first, "
                    "(3) Pilot with one low-risk bounded context."
                ),
                (
                    '{"optimist":"Strong upside in team autonomy and independent deploy cadence.",'
                    '"pessimist":"Operational complexity will triple; distributed tracing is non-trivial.",'
                    '"pragmatist":"Team lacks Kubernetes expertise — budget 3 months for upskilling.",'
                    '"analyst":"Shopify and Uber data show 40% velocity gain post-migration at 18-month mark.",'
                    '"devil_adv":"The monolith is not the bottleneck; slow releases are a process problem."}'
                ),
                2,
            ),
            (
                "seed-002",
                "Should we expand into the South-East Asian market next quarter?",
                (
                    "RECOMMENDATION: Defer full expansion by one quarter. Run a 60-day "
                    "pilot in Singapore only — lowest regulatory friction, English-friendly. "
                    "ACTION ITEMS: (1) Engage local legal counsel on data-residency rules, "
                    "(2) Localise payment gateway, "
                    "(3) Define success metric (≥200 paying customers) before scaling."
                ),
                (
                    '{"optimist":"SEA SaaS market growing at 22% CAGR; first-mover advantage is real.",'
                    '"pessimist":"Currency volatility and fragmented regulation across 11 jurisdictions.",'
                    '"pragmatist":"Support team is already at 95% capacity — need two hires first.",'
                    '"analyst":"Competitor X launched in SG and hit break-even in 5 months per SEC filing.",'
                    '"devil_adv":"Our NPS is 34 domestically — fix retention before chasing new markets."}'
                ),
                2,
            ),
        ]

        cursor.executemany(
            """
            INSERT INTO deliberations
                (session_id, topic, final_consensus, agent_positions,
                 rounds_completed, created_at)
            VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            """,
            seed,
        )
        conn.commit()
        print(f"[Database] Created and seeded: {path}")
    else:
        print(f"[Database] Using existing: {path}")

    conn.close()
    return path


def get_db_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Return a raw SQLite connection (caller is responsible for closing it)."""
    return sqlite3.connect(db_path or DB_PATH)