"""
Stage 1.3: Fetch REAL Official Quarterly Revenue from the Free U.S. SEC EDGAR API.

Downloads official XBRL company facts for our 5 tracked public companies
(SBUX, WMT, CMG, NFLX, AMZN), extracts single-quarter (~90-day) revenue
figures from 2022-2025, and saves them to data/raw/sec_quarterly_revenue.csv.
"""

import os
import time
import requests
import pandas as pd

# SEC EDGAR requires a descriptive User-Agent header (free, no API key needed)
HEADERS = {
    "User-Agent": "SpendSignalAI-PortfolioProject contact@spendsignal-demo.org"
}

# Official 10-digit SEC CIK identifiers for our 5 tracked companies
COMPANIES = {
    "SBUX": {"name": "Starbucks Corp.", "cik": "0000829224"},
    "WMT":  {"name": "Walmart Inc.", "cik": "0000104169"},
    "CMG":  {"name": "Chipotle Mexican Grill", "cik": "0001058090"},
    "NFLX": {"name": "Netflix Inc.", "cik": "0001065280"},
    "AMZN": {"name": "Amazon.com Inc.", "cik": "0001018724"},
}

# Companies report revenue under slightly different SEC accounting (XBRL) tags
REVENUE_TAGS = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
]


def fetch_company_quarterly_revenue(ticker: str, info: dict) -> list[dict]:
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{info['cik']}.json"
    print(f"Fetching live SEC EDGAR filings for {ticker} ({info['name']})...")

    resp = requests.get(url, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    data = resp.json()

    us_gaap = data.get("facts", {}).get("us-gaap", {})

    # Find the first revenue accounting tag that has USD data
    raw_entries = []
    for tag in REVENUE_TAGS:
        if tag in us_gaap and "USD" in us_gaap[tag].get("units", {}):
            raw_entries.extend(us_gaap[tag]["units"]["USD"])

    records = []
    for item in raw_entries:
        # Keep only official quarterly (10-Q) and annual (10-K) reports
        if item.get("form") not in ("10-Q", "10-K"):
            continue
        start_str = item.get("start")
        end_str = item.get("end")
        val = item.get("val")
        if not (start_str and end_str and val):
            continue

        start_dt = pd.to_datetime(start_str)
        end_dt = pd.to_datetime(end_str)
        duration_days = (end_dt - start_dt).days

        # Filter for single-quarter periods (~75 to 105 days) from 2022 onward
        if 75 <= duration_days <= 105 and end_dt.year >= 2022:
            records.append(
                {
                    "ticker": ticker,
                    "company_name": info["name"],
                    "period_start": start_str,
                    "period_end": end_str,
                    "fiscal_year": end_dt.year,
                    "calendar_quarter": f"{end_dt.year}-Q{(end_dt.month - 1) // 3 + 1}",
                    "form": item.get("form"),
                    "filed_date": item.get("filed"),
                    "revenue_usd": float(val),
                    "revenue_billions": round(float(val) / 1e9, 3),
                }
            )

    return records


def main():
    all_records = []
    for ticker, info in COMPANIES.items():
        try:
            recs = fetch_company_quarterly_revenue(ticker, info)
            all_records.extend(recs)
        except Exception as e:
            print(f"  [Warning] Could not fetch {ticker}: {e}")
        # Polite pause to respect SEC rate limits (max 10 requests/sec)
        time.sleep(0.25)

    df = pd.DataFrame(all_records)
    if df.empty:
        print("No SEC records fetched. Check internet access in Codespaces.")
        return

    # Deduplicate: if a quarter appears in multiple filings, keep the latest filed version
    df = (
        df.sort_values("filed_date")
        .drop_duplicates(subset=["ticker", "calendar_quarter"], keep="last")
        .sort_values(["ticker", "period_end"])
        .reset_index(drop=True)
    )

    os.makedirs("data/raw", exist_ok=True)
    output_path = "data/raw/sec_quarterly_revenue.csv"
    df.to_csv(output_path, index=False)

    print(f"\nSaved {len(df)} real SEC quarterly revenue records to {output_path}")
    print("\nLatest quarters fetched per company:")
    print(
        df.groupby("ticker")
        .tail(2)[["ticker", "calendar_quarter", "period_end", "revenue_billions", "form"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
