"""
Stage 6: Agentic AI Equity Research Analyst for SpendSignal AI (OpenRouter Free Backend).

Workflow:
  1. Detects relevant tickers & intent from the user's natural-language question.
  2. Executes live DuckDB warehouse tools:
       - get_company_kpis(ticker)     -> Quarterly Spend, YoY Growth, AOV, Retention
       - get_revenue_nowcast(ticker)  -> Card Nowcast vs. Real SEC 10-Q Revenue
       - check_dataops_health()       -> Feed Outage & Data Quality Risk Audit
       - get_all_companies_overview() -> Cross-company leaderboard for comparisons
  3. Sends grounded tool evidence to OpenRouter (free tier) to generate an appealing,
     institutional-grade Equity Research Brief.
  4. Automatically falls back to a structured grounded brief if OpenRouter is unreachable.
"""

import json
import os
import re
import duckdb
import requests

DB_PATH = "data/warehouse.duckdb"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Free OpenRouter models tried in order (automatic failover if one is busy)
FREE_MODELS = [
    "openrouter/free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "google/gemma-3-27b-it:free",
]

TRACKED_TICKERS = {
    "SBUX": "Starbucks",
    "WMT": "Walmart",
    "CMG": "Chipotle",
    "NFLX": "Netflix",
    "AMZN": "Amazon",
}

# ======================================================================
# 1. LIVE DUCKDB WAREHOUSE TOOLS
# ======================================================================

def get_company_kpis(ticker: str) -> dict:
    """Fetch latest quarterly card spend KPIs and MoM retention for a ticker."""
    ticker = ticker.upper().strip()
    con = duckdb.connect(DB_PATH, read_only=True)
    kpis = con.execute("""
        SELECT calendar_quarter, txn_count, active_users,
               panel_spend_usd, avg_order_value_usd, yoy_spend_growth_pct
        FROM main.mart_quarterly_kpis
        WHERE ticker = ?
        ORDER BY txn_year DESC, txn_quarter_num DESC
        LIMIT 4
    """, [ticker]).df()

    ret = con.execute("""
        SELECT ROUND(AVG(mom_retention_pct), 2) AS avg_mom_retention_pct
        FROM main.mart_customer_retention
        WHERE ticker = ?
          AND txn_month < (SELECT MAX(txn_month) FROM main.mart_customer_retention)
    """, [ticker]).fetchone()
    con.close()

    if kpis.empty:
        return {"error": f"No KPI data found for ticker '{ticker}'."}

    return {
        "ticker": ticker,
        "avg_mom_retention_pct": float(ret[0]) if ret and ret[0] is not None else None,
        "recent_quarters": kpis.to_dict(orient="records"),
    }


def get_revenue_nowcast(ticker: str) -> dict:
    """Compare card-panel revenue nowcast against real SEC 10-Q revenue."""
    ticker = ticker.upper().strip()
    con = duckdb.connect(DB_PATH, read_only=True)
    summary = con.execute("""
        SELECT * FROM main.mart_nowcast_summary WHERE ticker = ?
    """, [ticker]).df()

    history = con.execute("""
        SELECT calendar_quarter, actual_sec_revenue_billions,
               predicted_revenue_billions, abs_pct_error, split_type
        FROM main.mart_revenue_nowcast
        WHERE ticker = ?
        ORDER BY txn_year DESC, txn_quarter_num DESC
        LIMIT 4
    """, [ticker]).df()
    con.close()

    if summary.empty:
        return {"error": f"No nowcast data found for ticker '{ticker}'."}

    return {
        "ticker": ticker,
        "model_summary": summary.to_dict(orient="records")[0],
        "recent_backtest": history.to_dict(orient="records"),
    }


def get_all_companies_overview() -> dict:
    """Fetch cross-company summary across all 5 tracked tickers."""
    con = duckdb.connect(DB_PATH, read_only=True)
    df = con.execute("""
        SELECT s.ticker, s.company_name, s.oos_test_mape_pct,
               s.latest_quarter, s.latest_actual_rev_B, s.latest_nowcast_rev_B,
               k.avg_order_value_usd, k.yoy_spend_growth_pct
        FROM main.mart_nowcast_summary s
        LEFT JOIN main.mart_quarterly_kpis k
          ON s.ticker = k.ticker AND s.latest_quarter = k.calendar_quarter
        ORDER BY s.oos_test_mape_pct ASC
    """).df()
    con.close()
    return {"all_companies": df.to_dict(orient="records")}


def check_dataops_health() -> dict:
    """Audit pipeline data quality, rejected rows, and bank feed outages."""
    report_path = "data/dataops_health_report.json"
    if os.path.exists(report_path):
        with open(report_path, "r") as f:
            return json.load(f)

    con = duckdb.connect(DB_PATH, read_only=True)
    alerts = con.execute("""
        SELECT CAST(txn_date AS VARCHAR) AS date, txn_count,
               ROUND(rolling_mean_30d, 1) AS expected_mean, z_score, feed_status
        FROM main.dataops_feed_alerts
        WHERE feed_status NOT IN ('HEALTHY', 'BASELINE_WARMUP')
        ORDER BY z_score ASC
        LIMIT 10
    """).df()
    con.close()
    return {"flagged_dates": alerts.to_dict(orient="records")}


def _detect_tickers_in_question(question: str) -> list[str]:
    q_upper = question.upper()
    found = []
    for ticker, name in TRACKED_TICKERS.items():
        if re.search(rf"\b{ticker}\b", q_upper) or name.upper() in q_upper:
            found.append(ticker)
    return found


# ======================================================================
# 2. OPENROUTER LLM SYNTHESIS + GROUNDED FALLBACK
# ======================================================================

def _call_openrouter(question: str, evidence: dict, api_key: str) -> tuple[str, str]:
    """Call OpenRouter free models with grounded DuckDB warehouse evidence."""
    system_prompt = (
        "You are SpendSignal AI, a senior equity research & DataOps analyst at an alternative data firm "
        "(similar to YipitData). Answer the user's question in a crisp, executive, visually appealing "
        "Markdown format using ONLY the verified DuckDB warehouse data provided below. "
        "Include:\n"
        "1. **Executive Takeaway** (2-3 punchy sentences answering the user directly)\n"
        "2. **Key Financial & Card Panel Metrics** (bullet points or a clean Markdown table)\n"
        "3. **DataOps Risk & Reliability Note** (mention the 2025-11-15 bank feed outage if relevant)\n"
        "Never invent numbers not present in the warehouse evidence."
    )

    user_prompt = (
        f"USER QUESTION:\n{question}\n\n"
        f"VERIFIED DUCKDB WAREHOUSE EVIDENCE (JSON):\n{json.dumps(evidence, indent=2, default=str)}"
    )

    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://spendsignal-ai.streamlit.app",
        "X-Title": "SpendSignal AI",
    }

    last_error = None
    for model_name in FREE_MODELS:
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.25,
            "max_tokens": 900,
        }
        try:
            resp = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=35)
            if resp.status_code == 200:
                data = resp.json()
                text = data["choices"][0]["message"]["content"].strip()
                used_model = data.get("model", model_name)
                return text, used_model
            last_error = f"{model_name} -> HTTP {resp.status_code}: {resp.text[:160]}"
        except Exception as e:
            last_error = f"{model_name} -> {e}"

    raise RuntimeError(last_error or "OpenRouter request failed.")


def _format_grounded_fallback(question: str, evidence: dict) -> str:
    """Clean structured fallback if no OpenRouter key is configured."""
    lines = [
        "### SpendSignal AI — Equity Research Brief",
        f"**Query:** _{question}_\n",
    ]
    for ticker, bundle in evidence.get("company_details", {}).items():
        ms = bundle["nowcast"].get("model_summary", {})
        latest_q = bundle["kpis"].get("recent_quarters", [{}])[0]
        lines.append(f"#### {ticker} — {ms.get('company_name', ticker)}")
        lines.append(
            f"- **Card Panel ({latest_q.get('calendar_quarter')}):** "
            f"${latest_q.get('panel_spend_usd', 0):,.2f} across {latest_q.get('txn_count', 0):,} txns "
            f"(AOV: **${latest_q.get('avg_order_value_usd', 0):.2f}**, YoY Growth: **{latest_q.get('yoy_spend_growth_pct')}%**)"
        )
        lines.append(
            f"- **SEC 10-Q Nowcast ({ms.get('latest_quarter')}):** "
            f"Predicted **${ms.get('latest_nowcast_rev_B')}B** vs. Actual SEC **${ms.get('latest_actual_rev_B')}B** "
            f"(OOS MAPE: **{ms.get('oos_test_mape_pct')}%**)"
        )
        lines.append(f"- **MoM Customer Retention:** **{bundle['kpis'].get('avg_mom_retention_pct')}%**\n")

    health = evidence.get("dataops_health", {})
    outages = [d for d in health.get("flagged_dates", []) if d.get("z_score", 0) <= -5.0]
    lines.append("#### DataOps Reliability & Risk Audit")
    lines.append(
        f"- **Data Quality Gate:** Quarantined **{health.get('rejected_rows', 0):,}** defective rows "
        f"({health.get('rejection_rate_pct', 0)}% rejection rate)."
    )
    if outages:
        worst = outages[0]
        lines.append(
            f"- **Severe Feed Outage Alert:** Detected on **{worst['date']}** "
            f"({worst['txn_count']} txns vs. expected {worst['expected_mean']}, Z-score: **{worst['z_score']}**)."
        )
    return "\n".join(lines)


def ask_research_agent(question: str, api_key: str | None = None) -> tuple[str, list[dict]]:
    """Main entry point used by Streamlit UI and CLI."""
    tickers = _detect_tickers_in_question(question)
    tool_trace = []
    evidence = {"company_details": {}}

    # If user asked a broad question without naming a ticker, pull all 5 companies
    if not tickers:
        overview = get_all_companies_overview()
        evidence["overview"] = overview
        tool_trace.append({
            "tool": "get_all_companies_overview",
            "args": {},
            "output_preview": f"Loaded metrics for {len(overview['all_companies'])} public companies",
        })
        tickers = ["CMG", "SBUX"]

    for t in tickers:
        kpi = get_company_kpis(t)
        nowcast = get_revenue_nowcast(t)
        evidence["company_details"][t] = {"kpis": kpi, "nowcast": nowcast}
        tool_trace.append({
            "tool": "get_company_kpis",
            "args": {"ticker": t},
            "output_preview": f"Fetched {len(kpi.get('recent_quarters', []))} quarters",
        })
        tool_trace.append({
            "tool": "get_revenue_nowcast",
            "args": {"ticker": t},
            "output_preview": f"OOS MAPE: {nowcast.get('model_summary', {}).get('oos_test_mape_pct')}%",
        })

    health = check_dataops_health()
    evidence["dataops_health"] = health
    tool_trace.append({
        "tool": "check_dataops_health",
        "args": {},
        "output_preview": f"Quarantined {health.get('rejected_rows', 0)} bad rows; {health.get('critical_outage_days', 0)} outage alerts",
    })

    key = api_key or os.getenv("OPENROUTER_API_KEY")
    if key:
        try:
            memo, used_model = _call_openrouter(question, evidence, key)
            tool_trace.append({
                "tool": "openrouter_llm_synthesis",
                "args": {"model": used_model},
                "output_preview": "Generated executive brief from verified DuckDB outputs",
            })
            return memo, tool_trace
        except Exception as e:
            fallback = _format_grounded_fallback(question, evidence)
            return f"_Note: OpenRouter fallback triggered ({e}). Showing verified warehouse brief:_\n\n{fallback}", tool_trace

    return _format_grounded_fallback(question, evidence), tool_trace


if __name__ == "__main__":
    q = "How are Chipotle (CMG) and Starbucks (SBUX) performing vs. SEC revenue, and are there any DataOps feed risks?"
    memo, trace = ask_research_agent(q)
    for step in trace:
        print(f"  -> {step['tool']}({step['args']}) => {step['output_preview']}")
    print("\n" + memo)

