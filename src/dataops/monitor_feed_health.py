"""
Stage 3.2: DataOps Feed Health & Anomaly Monitor for SpendSignal AI.

Scans daily transaction volumes in main.stg_transactions using a 30-day
rolling baseline (Z-score) to detect silent bank feed outages or volume spikes.
Saves alerts to DuckDB (main.dataops_feed_alerts) and data/dataops_health_report.json.
"""

import json
import os
import duckdb
import pandas as pd


def run_dataops_monitor(db_path: str = "data/warehouse.duckdb"):
    con = duckdb.connect(db_path)

    # 1. Check raw vs. cleaned row counts (Data Quality Rejection Rate)
    raw_count = con.execute("SELECT COUNT(*) FROM raw.raw_transactions").fetchone()[0]
    clean_count = con.execute("SELECT COUNT(*) FROM main.stg_transactions").fetchone()[0]
    rejected_count = raw_count - clean_count
    rejection_rate_pct = round((rejected_count / raw_count) * 100, 3)

    # 2. Aggregate daily transaction volume from clean staging table
    daily = con.execute("""
        SELECT
            txn_date,
            COUNT(*) AS txn_count,
            ROUND(SUM(amount_usd), 2) AS total_spend_usd
        FROM main.stg_transactions
        GROUP BY txn_date
        ORDER BY txn_date
    """).df()

    # 3. Compute 30-day rolling mean & std (shifted by 1 day so today doesn't bias its own baseline)
    daily["rolling_mean_30d"] = daily["txn_count"].shift(1).rolling(window=30, min_periods=14).mean()
    daily["rolling_std_30d"] = daily["txn_count"].shift(1).rolling(window=30, min_periods=14).std()

    daily["z_score"] = (
        (daily["txn_count"] - daily["rolling_mean_30d"]) / daily["rolling_std_30d"]
    ).round(2)

    def classify_status(z):
        if pd.isna(z):
            return "BASELINE_WARMUP"
        if z <= -3.0:
            return "CRITICAL_OUTAGE"
        if z >= 3.5:
            return "VOLUME_SPIKE"
        return "HEALTHY"

    daily["feed_status"] = daily["z_score"].apply(classify_status)

    # 4. Save full daily health log back into DuckDB for Dashboard & AI Agent
    con.execute("CREATE OR REPLACE TABLE main.dataops_feed_alerts AS SELECT * FROM daily")

    anomalies = daily[daily["feed_status"].isin(["CRITICAL_OUTAGE", "VOLUME_SPIKE"])]

    # 5. Save concise JSON summary report
    report = {
        "raw_rows": int(raw_count),
        "clean_rows": int(clean_count),
        "rejected_rows": int(rejected_count),
        "rejection_rate_pct": rejection_rate_pct,
        "days_monitored": int(len(daily)),
        "critical_outage_days": int((daily["feed_status"] == "CRITICAL_OUTAGE").sum()),
        "volume_spike_days": int((daily["feed_status"] == "VOLUME_SPIKE").sum()),
        "flagged_dates": [
            {
                "date": str(row["txn_date"])[:10],
                "txn_count": int(row["txn_count"]),
                "expected_mean": round(float(row["rolling_mean_30d"]), 1),
                "z_score": float(row["z_score"]),
                "status": row["feed_status"],
            }
            for _, row in anomalies.iterrows()
        ],
    }

    os.makedirs("data", exist_ok=True)
    with open("data/dataops_health_report.json", "w") as f:
        json.dump(report, f, indent=2)

    con.close()

    print("=" * 60)
    print("SPENDSIGNAL AI — DATAOPS PIPELINE HEALTH REPORT")
    print("=" * 60)
    print(f"Raw Rows Ingested:     {raw_count:,}")
    print(f"Clean Rows Passed:     {clean_count:,}")
    print(f"Bad Rows Quarantined:  {rejected_count:,} ({rejection_rate_pct}%)")
    print(f"Total Days Monitored:  {len(daily):,}")
    print(f"Anomalies Detected:    {len(anomalies)}")
    print("-" * 60)
    if not anomalies.empty:
        print("FLAGGED FEED ANOMALIES:")
        print(
            anomalies[["txn_date", "txn_count", "rolling_mean_30d", "z_score", "feed_status"]]
            .to_string(index=False)
        )
    else:
        print("All days healthy — no feed outages detected.")
    print("=" * 60)


if __name__ == "__main__":
    run_dataops_monitor()
