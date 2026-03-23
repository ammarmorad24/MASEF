import sqlite3
import csv
import os
from pathlib import Path
from typing import Optional

# Database paths
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "sales.db"
CSV_PATH = BASE_DIR / "sales_data.csv"


def _create_sales_table(cursor: sqlite3.Cursor) -> None:
    """Create the sales table with fixed schema from the CSV headers."""
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS sales (
            Product_ID INTEGER,
            Sale_Date TEXT,
            Sales_Rep TEXT,
            Region TEXT,
            Sales_Amount REAL,
            Quantity_Sold INTEGER,
            Product_Category TEXT,
            Unit_Cost REAL,
            Unit_Price REAL,
            Customer_Type TEXT,
            Discount REAL,
            Payment_Method TEXT,
            Sales_Channel TEXT,
            Region_and_Sales_Rep TEXT
        )
        """
    )


def setup_database(
    db_path: Optional[str] = None,
    csv_path: Optional[str] = None,
    recreate: bool = True,
) -> str:
    """
    Create and populate SQLite DB from sales_data.csv.

    Args:
        db_path: Optional custom database file path.
        csv_path: Optional custom CSV file path.
        recreate: If True, existing rows are replaced from CSV.

    Returns:
        Absolute path to the created SQLite database.
    """
    db_file = Path(db_path) if db_path else DB_PATH
    source_csv = Path(csv_path) if csv_path else CSV_PATH

    if not source_csv.exists():
        raise FileNotFoundError(f"CSV file not found: {source_csv}")

    conn = sqlite3.connect(str(db_file))
    cursor = conn.cursor()

    _create_sales_table(cursor)

    if recreate:
        cursor.execute("DELETE FROM sales")

    with source_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = [
            (
                int(row["Product_ID"]),
                row["Sale_Date"],
                row["Sales_Rep"],
                row["Region"],
                float(row["Sales_Amount"]),
                int(row["Quantity_Sold"]),
                row["Product_Category"],
                float(row["Unit_Cost"]),
                float(row["Unit_Price"]),
                row["Customer_Type"],
                float(row["Discount"]),
                row["Payment_Method"],
                row["Sales_Channel"],
                row["Region_and_Sales_Rep"],
            )
            for row in reader
        ]

    cursor.executemany(
        """
        INSERT INTO sales (
            Product_ID,
            Sale_Date,
            Sales_Rep,
            Region,
            Sales_Amount,
            Quantity_Sold,
            Product_Category,
            Unit_Cost,
            Unit_Price,
            Customer_Type,
            Discount,
            Payment_Method,
            Sales_Channel,
            Region_and_Sales_Rep
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        ,
        rows,
    )

    conn.commit()
    conn.close()

    print(f"[Database] Imported {len(rows)} rows into: {db_file}")
    return str(db_file.resolve())


def get_db_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Get a SQLite connection to the sales database."""
    target = Path(db_path) if db_path else DB_PATH
    return sqlite3.connect(str(target))


if __name__ == "__main__":
    setup_database()
