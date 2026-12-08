"""
Stage 7: SpendSignal AI — Interactive Financial Intelligence & Agentic Research App.

4-Tab Portfolio Web Application:
  1. Executive Revenue Nowcast (Card Spend vs. Real SEC 10-Q Revenue + KPIs)
  2. AI Merchant Normalization (Messy Bank Strings -> Stock Tickers)
  3. DataOps Pipeline Monitor (Quality Gate + Bank Feed Outage Anomaly Chart)
  4. Agentic AI Research Analyst (Live DuckDB Tools + OpenRouter Free Backend)
"""

import json
import os
import sys
import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Allow importing our Stage 6 agent from src/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.agent.research_agent import ask_research_agent

DB_PATH = "data/warehouse.duckdb"
HEALTH_REPORT_PATH = "data/dataops_health_report.json"

st.set_page_config(
    page_title="SpendSignal AI | Alt-Data & Equity Research",
    page_icon="📈",
    layout="wide",
)

# ------------------------------------------------------------------
# Custom Modern Fintech Theme & Footer Styling
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #F4F7FB 0%, #E8F0FA 100%);
        color: #0F172A;
    }
    section[data-testid="stSidebar"] {
        background-color: #E2ECF8;
        border-right: 1px solid #CBD5E1;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #DCE6F2;
        padding: 14px 18px;
        border-radius: 12px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06);
    }
    .footer-credit {
        text-align: center;
        color: #334155;
        font-size: 0.98rem;
        margin-top: 2.5rem;
        padding: 1.1rem 0;
        border-top: 1px solid #CBD5E1;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_backend_api_key() -> str | None:
    """Safely load OPENROUTER_API_KEY from Streamlit Secrets or env vars."""
    try:
        if "OPENROUTER_API_KEY" in st.secrets:
            return st.secrets["OPENROUTER_API_KEY"]
    except Exception:
        pass
    return os.getenv("OPENROUTER_API_KEY")


@st.cache_data(ttl=300)
def load_warehouse_data():
    con = duckdb.connect(DB_PATH, read_only=True)
    data = {
        "nowcast": con.execute(
            "SELECT * FROM main.mart_revenue_nowcast ORDER BY ticker, txn_year, txn_quarter_num"
        ).df(),
        "summary": con.execute(
            "SELECT * FROM main.mart_nowcast_summary ORDER BY ticker"
        ).df(),
        "kpis": con.execute(
            "SELECT * FROM main.mart_quarterly_kpis ORDER BY ticker, txn_year, txn_quarter_num"
        ).df(),
        "retention": con.execute(
            "SELECT * FROM main.mart_customer_retention ORDER BY ticker, txn_month"
        ).df(),
        "alerts": con.execute(
            "SELECT * FROM main.dataops_feed_alerts ORDER BY txn_date"
        ).df(),
        "merchant_summary": con.execute("""
            SELECT ticker, company_name, COUNT(*) AS txn_count,
                   ROUND(SUM(amount_usd), 2) AS total_spend_usd,
                   ROUND(AVG(match_confidence), 3) AS avg_confidence
            FROM main.fct_mapped_transactions
            GROUP BY ticker, company_name
            ORDER BY total_spend_usd DESC
        """).df(),
        "merchant_sample": con.execute("""
            SELECT merchant_raw, merchant_clean, ticker, company_name, match_confidence
            FROM main.dim_merchant_mapping
            ORDER BY match_confidence ASC
            LIMIT 250
        """).df(),
    }
    con.close()
    return data


def load_health_report():
    if os.path.exists(HEALTH_REPORT_PATH):
        with open(HEALTH_REPORT_PATH, "r") as f:
            return json.load(f)
    return {}


# ------------------------------------------------------------------
# Header & Sidebar
# ------------------------------------------------------------------
st.title("📈 SpendSignal AI")
st.caption(
    "Alternative Transaction Data Platform • DuckDB + dbt DataOps • NLP Ticker Mapping • SEC 10-Q Revenue Nowcasting • Agentic AI"
)

if not os.path.exists(DB_PATH):
    st.error("Warehouse not found at `data/warehouse.duckdb`. Run the pipeline first.")
    st.stop()

data = load_warehouse_data()
health = load_health_report()
openrouter_key = get_backend_api_key()

with st.sidebar:
    st.header("⚙️ Controls")
    tickers = sorted(data["summary"]["ticker"].unique().tolist())
    default_idx = tickers.index("CMG") if "CMG" in tickers else 0
    selected_ticker = st.selectbox("Select Public Company (Ticker)", tickers, index=default_idx)

    st.divider()
    st.subheader("🤖 AI Agent Engine")
    if openrouter_key:
        st.success("AI Agent Active 🟢")
    else:
        st.info("Grounded Warehouse Tool Mode Active")

    st.divider()
    st.markdown("**Tech Stack ($0 Open-Source):**")
    st.markdown(
        "- **Warehouse:** DuckDB + dbt Core\n"
        "- **DataOps:** dbt Tests + Z-Score Monitor\n"
        "- **NLP / ML:** TF-IDF Char N-Grams + Ridge\n"
        "- **Finance Truth:** Live SEC EDGAR API\n"
        "- **GenAI:** OpenRouter + Live DuckDB Tools"
    )

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Revenue Nowcast & KPIs",
    "🧠 AI Merchant Mapping",
    "🛡️ DataOps Pipeline Health",
    "🤖 AI Equity Research Agent",
])

# ==================================================================
# TAB 1: EXECUTIVE REVENUE NOWCAST & FINANCIAL KPIs
# ==================================================================
with tab1:
    t_summary = data["summary"][data["summary"]["ticker"] == selected_ticker].iloc[0]
    t_nowcast = data["nowcast"][data["nowcast"]["ticker"] == selected_ticker]
    t_kpis = data["kpis"][data["kpis"]["ticker"] == selected_ticker]
    t_ret = data["retention"][data["retention"]["ticker"] == selected_ticker]

    st.subheader(f"{selected_ticker} — {t_summary['company_name']}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        f"Latest SEC Actual ({t_summary['latest_quarter']})",
        f"${t_summary['latest_actual_rev_B']:.2f}B",
    )
    c2.metric(
        f"Card Nowcast ({t_summary['latest_quarter']})",
        f"${t_summary['latest_nowcast_rev_B']:.2f}B",
        delta=f"OOS MAPE: {t_summary['oos_test_mape_pct']:.2f}%",
        delta_color="off",
    )
    latest_kpi = t_kpis.iloc[-1]
    c3.metric(
        f"Avg Order Value ({latest_kpi['calendar_quarter']})",
        f"${latest_kpi['avg_order_value_usd']:.2f}",
    )
    yoy_val = latest_kpi["yoy_spend_growth_pct"]
    c4.metric(
        "YoY Card Spend Growth",
        f"{yoy_val:.2f}%" if pd.notna(yoy_val) else "N/A",
    )

    col_left, col_right = st.columns([3, 2])
    with col_left:
        fig_rev = go.Figure()
        fig_rev.add_trace(go.Bar(
            x=t_nowcast["calendar_quarter"],
            y=t_nowcast["actual_sec_revenue_billions"],
            name="Actual SEC 10-Q Revenue ($B)",
            marker_color="#1D4ED8",
        ))
        fig_rev.add_trace(go.Scatter(
            x=t_nowcast["calendar_quarter"],
            y=t_nowcast["predicted_revenue_billions"],
            name="Card Panel Nowcast ($B)",
            mode="lines+markers",
            line=dict(color="#EA580C", width=3),
            marker=dict(size=9),
        ))
        fig_rev.update_layout(
            title=f"{selected_ticker}: Actual SEC Revenue vs. Card Panel Nowcast",
            xaxis_title="Quarter",
            yaxis_title="Revenue ($ Billions)",
            legend=dict(orientation="h", y=1.12),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            height=400,
        )
        st.plotly_chart(fig_rev, width="stretch")

    with col_right:
        fig_ret = px.line(
            t_ret.iloc[:-1],
            x="txn_month",
            y="mom_retention_pct",
            title=f"{selected_ticker}: Month-over-Month Customer Retention (%)",
            markers=True,
        )
        fig_ret.update_traces(line_color="#15803D")
        fig_ret.update_layout(
            xaxis_title="Month",
            yaxis_title="Retention (%)",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            height=400,
        )
        st.plotly_chart(fig_ret, width="stretch")

    st.markdown("#### All Tracked Companies — Backtest Summary")
    st.dataframe(data["summary"], width="stretch", hide_index=True)

# ==================================================================
# TAB 2: AI MERCHANT NORMALIZATION
# ==================================================================
with tab2:
    st.subheader("NLP Entity Resolution: Messy Bank Strings → Stock Tickers")
    st.write(
        "Uses Character N-Gram TF-IDF Vectorization + Cosine Similarity to normalize noisy bank descriptors "
        "(`SQ *STRBCKS #4021 NY` → `SBUX`) while filtering out non-tracked noise merchants (`SHELL OIL` → `UNMAPPED`)."
    )

    col_m1, col_m2 = st.columns([2, 3])
    with col_m1:
        st.dataframe(data["merchant_summary"], width="stretch", hide_index=True)
    with col_m2:
        fig_m = px.bar(
            data["merchant_summary"],
            x="ticker",
            y="total_spend_usd",
            color="avg_confidence",
            color_continuous_scale="Viridis",
            title="Mapped Panel Spend ($) & Avg AI Confidence by Ticker",
        )
        fig_m.update_layout(paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF")
        st.plotly_chart(fig_m, width="stretch")

    st.markdown("#### Inspect Raw-to-Ticker Mappings (Including Rejected Noise)")
    search_term = st.text_input("Filter merchant strings (e.g., STRBCKS, WALMART, SHELL, AMZN):", "")
    sample_df = data["merchant_sample"]
    if search_term:
        sample_df = sample_df[
            sample_df["merchant_raw"].str.contains(search_term.upper(), na=False)
            | sample_df["ticker"].str.contains(search_term.upper(), na=False)
        ]
    st.dataframe(sample_df.head(50), width="stretch", hide_index=True)

# ==================================================================
# TAB 3: DATAOPS PIPELINE HEALTH & OUTAGE MONITOR
# ==================================================================
with tab3:
    st.subheader("DataOps Quality Gate & Bank Feed Outage Monitor")

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Raw Rows Ingested", f"{health.get('raw_rows', 0):,}")
    d2.metric("Clean Rows Passed", f"{health.get('clean_rows', 0):,}")
    d3.metric(
        "Bad Rows Quarantined",
        f"{health.get('rejected_rows', 0):,}",
        delta=f"{health.get('rejection_rate_pct', 0)}% rejected",
        delta_color="off",
    )
    d4.metric("Critical Outage Alerts", f"{health.get('critical_outage_days', 0)}")

    alerts_df = data["alerts"]
    outages = alerts_df[alerts_df["feed_status"] == "CRITICAL_OUTAGE"]

    fig_ops = go.Figure()
    fig_ops.add_trace(go.Scatter(
        x=alerts_df["txn_date"],
        y=alerts_df["txn_count"],
        mode="lines",
        name="Daily Transaction Volume",
        line=dict(color="#93C5FD", width=1.5),
    ))
    fig_ops.add_trace(go.Scatter(
        x=alerts_df["txn_date"],
        y=alerts_df["rolling_mean_30d"],
        mode="lines",
        name="30-Day Rolling Baseline",
        line=dict(color="#1D4ED8", width=2),
    ))
    fig_ops.add_trace(go.Scatter(
        x=outages["txn_date"],
        y=outages["txn_count"],
        mode="markers",
        name="CRITICAL OUTAGE (Z <= -3.0)",
        marker=dict(color="#DC2626", size=11, symbol="x"),
    ))
    fig_ops.update_layout(
        title="Daily Bank Feed Volume vs. 30-Day Baseline (Automated Outage Detection)",
        xaxis_title="Date",
        yaxis_title="Daily Transactions",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=420,
    )
    st.plotly_chart(fig_ops, width="stretch")

    st.markdown("#### Flagged Feed Anomalies Log")
    flagged = alerts_df[alerts_df["feed_status"].isin(["CRITICAL_OUTAGE", "VOLUME_SPIKE"])]
    st.dataframe(flagged.sort_values("z_score"), width="stretch", hide_index=True)

# ==================================================================
# TAB 4: AGENTIC AI EQUITY RESEARCH ANALYST
# ==================================================================
with tab4:
    st.subheader("🤖 Agentic AI Equity Research Analyst")
    st.write(
        "Ask a financial or DataOps question in plain English. The agent autonomously queries live DuckDB "
        "warehouse tools (KPIs, SEC Revenue Nowcast, and DataOps Outage Audit) and synthesizes an executive brief."
    )

    sample_prompts = [
        "How are Chipotle (CMG) and Starbucks (SBUX) performing vs. SEC revenue, and are there any DataOps feed risks?",
        "Compare Walmart (WMT) and Amazon (AMZN) card spend growth and forecast accuracy.",
        "Which company has the best forecast accuracy and what DataOps risks should I watch in Q4 2025?",
    ]
    chosen_sample = st.selectbox("Or pick a sample investor question:", sample_prompts)
    user_question = st.text_area("Your Research Question:", value=chosen_sample, height=80)

    if st.button("🚀 Run Research Agent", type="primary"):
        with st.spinner("Agent querying DuckDB warehouse, SEC benchmarks, and DataOps alerts..."):
            memo, trace = ask_research_agent(user_question, api_key=openrouter_key)

        with st.expander(f"🔎 Agent Tool Execution Trace ({len(trace)} live tool calls)", expanded=True):
            for i, step in enumerate(trace, 1):
                st.code(f"{i}. {step['tool']}({step['args']})  -->  {step['output_preview']}", language="text")

        st.markdown("---")
        st.markdown(memo)

# ------------------------------------------------------------------
# Footer Credit
# ------------------------------------------------------------------
st.markdown(
    '<div class="footer-credit">Made with ❤️ by <strong>Azad Bhasme</strong> • SpendSignal AI</div>',
    unsafe_allow_html=True,
)
