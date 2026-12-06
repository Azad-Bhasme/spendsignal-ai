"""
Stage 2.1: Load Raw CSV Files into our DuckDB Data Warehouse.

Creates data/warehouse.duckdb with a `raw` schema containing:
  - raw.raw_transactions
  - raw.sec_quarterly_revenue
"""

import os
import duckdb


def load_raw_tables():
    os.makedirs("data", exist_ok=True)
    db_path = "data/warehouse.duckdb"

    # Connect to (or create) our local DuckDB warehouse file
    con = duckdb.connect(db_path)

    # Create a dedicated 'raw' schema (best practice in enterprise warehouses)
    con.execute("CREATE SCHEMA IF NOT EXISTS raw;")

    # Load raw messy bank transactions
    con.execute("""
        CREATE OR REPLACE TABLE raw.raw_transactions AS
        SELECT * FROM read_csv_auto('data/raw/raw_transactions.csv', header=True);
    """)

    # Load real SEC quarterly revenue
    con.execute("""
        CREATE OR REPLACE TABLE raw.sec_quarterly_revenue AS
        SELECT * FROM read_csv_auto('data/raw/sec_quarterly_revenue.csv', header=True);
    """)

    # Verify row counts using SQL
    txn_count = con.execute("SELECT COUNT(*) FROM raw.raw_transactions").fetchone()[0]
    sec_count = con.execute("SELECT COUNT(*) FROM raw.sec_quarterly_revenue").fetchone()[0]

    print(f"Loaded DuckDB warehouse at: {db_path}")
    print(f"  - raw.raw_transactions:      {txn_count:,} rows")
    print(f"  - raw.sec_quarterly_revenue: {sec_count:,} rows")

    # Quick SQL preview
    print("\nQuick SQL check — Top 5 raw merchant strings:")
    preview = con.execute("""
        SELECT merchant_raw, COUNT(*) AS txn_count, ROUND(AVG(amount_usd), 2) AS avg_amt
        FROM raw.raw_transactions
        GROUP BY merchant_raw
        ORDER BY txn_count DESC
        LIMIT 5
    """).df()
    print(preview.to_string(index=False))

    con.close()


if __name__ == "__main__":
    load_raw_tables()
