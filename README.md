# 📈 SpendSignal AI

## 🧠 About the Project
**SpendSignal AI** is an end-to-end **Alternative Transaction Data, DataOps & Agentic AI Equity Research Platform**. It transforms noisy, raw credit/debit card transaction feeds into real-time corporate sales insights—cleaning bad data automatically, mapping messy bank merchant strings to public stock tickers (`SBUX`, `WMT`, `CMG`, `NFLX`, `AMZN`), forecasting quarterly revenue against **real SEC EDGAR 10-Q filings**, and powering an autonomous **AI Equity Research Agent** that queries the live warehouse to generate investment briefs.

---

## 🚀 Features
- **Live SEC Financial Integration:** Pulls official quarterly 10-Q revenue filings directly from the U.S. **SEC EDGAR API** for 5 public companies (`SBUX`, `WMT`, `CMG`, `NFLX`, `AMZN`).
- **Automated DataOps & Quality Gate:** Cleans 120K+ raw bank transactions via **dbt Core + DuckDB** with 6 automated schema/contract tests and a **30-day rolling Z-score monitor** that flags silent bank feed outages (catching a severe outage at `Z = -8.28`).
- **NLP Merchant Normalization:** Uses **Character N-Gram TF-IDF Vectorization & Cosine Similarity** to map messy bank strings (e.g., `SQ *STRBCKS #4021 NY` → `SBUX`) while filtering out non-tracked noise stores (`SHELL OIL` → `UNMAPPED`).
- **Financial KPIs & Revenue Nowcasting:** Computes YoY spend growth, Average Order Value (AOV), Month-over-Month customer retention, and trains a **Ridge Regression** nowcasting model backtested against real SEC 10-Q revenue (achieving **3.26% OOS MAPE** on Chipotle and **4.93%** on Starbucks).
- **Agentic AI Equity Research Analyst:** Multi-tool AI agent (**Google Gemini 2.5 Flash** function calling + grounded fallback) that autonomously queries DuckDB (KPIs, SEC Nowcast, DataOps Health, and read-only Text-to-SQL) to write structured research memos.
- **Interactive 4-Tab Dashboard:** Built with **Streamlit & Plotly** for exploring revenue forecasts, merchant mappings, DataOps outage alerts, and live AI agent Q&A.


🔺Live App🔻: [https://spendsignal-aib.streamlit.app/](https://spendsignal-aib.streamlit.app/)


---

## 🏗️ Architecture
```mermaid
graph LR
    A[Messy Bank Feed + Live SEC EDGAR API] --> B[DuckDB Warehouse + dbt Core]
    B --> C[DataOps Gate: dbt Tests + Z-Score Outage Monitor]
    C --> D[NLP Merchant Mapper: Char N-Gram + Cosine Sim]
    D --> E[Finance Marts & Ridge Revenue Nowcasting]
    E --> F[Agentic AI Analyst: Gemini + Live DuckDB Tools]
    F --> G[4-Tab Interactive Streamlit Web App]
