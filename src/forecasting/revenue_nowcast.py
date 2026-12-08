"""
Stage 5: Financial KPIs, Customer Retention & Revenue Nowcasting Engine.

Builds 3 business-ready analytics marts in DuckDB (data/warehouse.duckdb):
  1. main.mart_quarterly_kpis      - Quarterly Spend, AOV, Active Users, YoY Growth
  2. main.mart_customer_retention  - Month-over-Month repeat customer retention rate
  3. main.mart_revenue_nowcast     - Ridge Regression predicting real SEC 10-Q revenue
                                     from card spend (with out-of-sample backtest)
"""

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_financial_marts(db_path: str = "data/warehouse.duckdb"):
    con = duckdb.connect(db_path)

    # ------------------------------------------------------------------
    # 1. Quarterly Investor KPIs (SQL Mart)
    # ------------------------------------------------------------------
    con.execute("""
        CREATE OR REPLACE TABLE main.mart_quarterly_kpis AS
        WITH base AS (
            SELECT
                ticker,
                company_name,
                txn_year,
                txn_quarter_num,
                calendar_quarter,
                COUNT(*) AS txn_count,
                COUNT(DISTINCT user_id) AS active_users,
                ROUND(SUM(amount_usd), 2) AS panel_spend_usd,
                ROUND(AVG(amount_usd), 2) AS avg_order_value_usd
            FROM main.fct_mapped_transactions
            WHERE ticker != 'UNMAPPED'
            GROUP BY ticker, company_name, txn_year, txn_quarter_num, calendar_quarter
        )
        SELECT
            ticker,
            company_name,
            txn_year,
            txn_quarter_num,
            calendar_quarter,
            txn_count,
            active_users,
            panel_spend_usd,
            avg_order_value_usd,
            ROUND(panel_spend_usd / NULLIF(active_users, 0), 2) AS spend_per_user_usd,
            ROUND(
                (panel_spend_usd - LAG(panel_spend_usd, 4) OVER (
                    PARTITION BY ticker ORDER BY txn_year, txn_quarter_num
                )) * 100.0 / NULLIF(
                    LAG(panel_spend_usd, 4) OVER (
                        PARTITION BY ticker ORDER BY txn_year, txn_quarter_num
                    ), 0
                ),
                2
            ) AS yoy_spend_growth_pct
        FROM base
        ORDER BY ticker, txn_year, txn_quarter_num
    """)

    # ------------------------------------------------------------------
    # 2. Month-over-Month Customer Retention Mart (SQL)
    # ------------------------------------------------------------------
    con.execute("""
        CREATE OR REPLACE TABLE main.mart_customer_retention AS
        WITH monthly_users AS (
            SELECT DISTINCT
                ticker,
                company_name,
                DATE_TRUNC('month', txn_date) AS txn_month,
                user_id
            FROM main.fct_mapped_transactions
            WHERE ticker != 'UNMAPPED'
        ),
        retained AS (
            SELECT
                curr.ticker,
                curr.company_name,
                curr.txn_month,
                COUNT(DISTINCT curr.user_id) AS active_users,
                COUNT(DISTINCT nxt.user_id) AS retained_next_month_users
            FROM monthly_users curr
            LEFT JOIN monthly_users nxt
                ON curr.ticker = nxt.ticker
               AND curr.user_id = nxt.user_id
               AND nxt.txn_month = curr.txn_month + INTERVAL 1 MONTH
            GROUP BY curr.ticker, curr.company_name, curr.txn_month
        )
        SELECT
            ticker,
            company_name,
            txn_month,
            active_users,
            retained_next_month_users,
            ROUND(retained_next_month_users * 100.0 / NULLIF(active_users, 0), 2) AS mom_retention_pct
        FROM retained
        ORDER BY ticker, txn_month
    """)

    # ------------------------------------------------------------------
    # 3. Revenue Nowcasting Model (Card Panel Spend -> Real SEC 10-Q Revenue)
    # ------------------------------------------------------------------
    joined = con.execute("""
        SELECT
            k.ticker,
            k.company_name,
            k.txn_year,
            k.txn_quarter_num,
            k.calendar_quarter,
            k.txn_count,
            k.active_users,
            k.panel_spend_usd,
            k.avg_order_value_usd,
            k.yoy_spend_growth_pct,
            s.revenue_billions AS actual_sec_revenue_billions,
            s.filed_date
        FROM main.mart_quarterly_kpis k
        INNER JOIN raw.sec_quarterly_revenue s
            ON k.ticker = s.ticker
           AND k.calendar_quarter = s.calendar_quarter
        ORDER BY k.ticker, k.txn_year, k.txn_quarter_num
    """).df()

    nowcast_frames = []
    metrics_rows = []

    for ticker, grp in joined.groupby("ticker"):
        grp = grp.sort_values(["txn_year", "txn_quarter_num"]).reset_index(drop=True)
        grp["is_q4"] = (grp["txn_quarter_num"] == 4).astype(int)

        features = ["panel_spend_usd", "txn_count", "is_q4"]
        X = grp[features].values
        y = grp["actual_sec_revenue_billions"].values

        # Time-ordered split: hold out the latest 2 quarters for honest out-of-sample testing
        n_test = 2 if len(grp) >= 6 else 1
        split_idx = len(grp) - n_test

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=5.0)),
        ])
        model.fit(X[:split_idx], y[:split_idx])

        preds = model.predict(X)
        grp["predicted_revenue_billions"] = np.round(preds, 3)
        grp["abs_pct_error"] = np.round(
            np.abs((grp["actual_sec_revenue_billions"] - grp["predicted_revenue_billions"])
                   / grp["actual_sec_revenue_billions"]) * 100.0,
            2,
        )
        grp["split_type"] = ["TRAIN"] * split_idx + ["TEST_OOS"] * n_test

        test_mape = float(grp.loc[grp["split_type"] == "TEST_OOS", "abs_pct_error"].mean())
        overall_mape = float(grp["abs_pct_error"].mean())

        metrics_rows.append({
            "ticker": ticker,
            "company_name": grp["company_name"].iloc[0],
            "quarters_matched": int(len(grp)),
            "oos_test_mape_pct": round(test_mape, 2),
            "overall_mape_pct": round(overall_mape, 2),
            "latest_quarter": grp["calendar_quarter"].iloc[-1],
            "latest_actual_rev_B": round(float(grp["actual_sec_revenue_billions"].iloc[-1]), 2),
            "latest_nowcast_rev_B": round(float(grp["predicted_revenue_billions"].iloc[-1]), 2),
        })

        nowcast_frames.append(grp)

    nowcast_df = pd.concat(nowcast_frames, ignore_index=True)
    metrics_df = pd.DataFrame(metrics_rows)

    con.execute("CREATE OR REPLACE TABLE main.mart_revenue_nowcast AS SELECT * FROM nowcast_df")
    con.execute("CREATE OR REPLACE TABLE main.mart_nowcast_summary AS SELECT * FROM metrics_df")

    # Quick retention summary per ticker
    ret_summary = con.execute("""
        SELECT
            ticker,
            ROUND(AVG(mom_retention_pct), 2) AS avg_mom_retention_pct
        FROM main.mart_customer_retention
        WHERE txn_month < (SELECT MAX(txn_month) FROM main.mart_customer_retention)
        GROUP BY ticker
        ORDER BY avg_mom_retention_pct DESC
    """).df()

    con.close()

    print("=" * 80)
    print("STAGE 5 COMPLETE — REVENUE NOWCASTING vs. REAL SEC 10-Q EARNINGS")
    print("=" * 80)
    print(metrics_df.to_string(index=False))

    print("\nAverage Month-over-Month Customer Retention by Ticker:")
    print(ret_summary.to_string(index=False))
    print("=" * 80)


if __name__ == "__main__":
    build_financial_marts()
