"""
Stage 4: AI/NLP Merchant Normalization Engine (TF-IDF Character N-Gram Embeddings + Cosine Similarity).

Maps messy bank descriptor strings (e.g., 'SQ *STRBCKS #4021 NY') to official
public stock tickers (SBUX, WMT, CMG, NFLX, AMZN) using character n-gram
vector embeddings and cosine similarity matching.

Outputs two tables into DuckDB:
  - main.dim_merchant_mapping    (unique raw merchant -> ticker + confidence)
  - main.fct_mapped_transactions (all clean transactions enriched with ticker)
"""

import re
import duckdb
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Official company reference catalog (Ticker, Company Name, Known Alias)
REFERENCE_CATALOG = [
    # Starbucks (SBUX)
    ("SBUX", "Starbucks Corp.", "STARBUCKS"),
    ("SBUX", "Starbucks Corp.", "STARBUCKS STORE"),
    ("SBUX", "Starbucks Corp.", "SBUX MOBILE RELOAD"),
    ("SBUX", "Starbucks Corp.", "STRBCKS"),
    ("SBUX", "Starbucks Corp.", "STARBUCKS COFFEE"),
    # Walmart (WMT)
    ("WMT", "Walmart Inc.", "WALMART"),
    ("WMT", "Walmart Inc.", "WAL MART"),
    ("WMT", "Walmart Inc.", "WALMART SUPERCENTER"),
    ("WMT", "Walmart Inc.", "WM SUPRCTR"),
    ("WMT", "Walmart Inc.", "WMT GROCERY PICKUP"),
    ("WMT", "Walmart Inc.", "WALMART.COM"),
    # Chipotle (CMG)
    ("CMG", "Chipotle Mexican Grill", "CHIPOTLE"),
    ("CMG", "Chipotle Mexican Grill", "CHIPOTLE MEXICAN GRILL"),
    ("CMG", "Chipotle Mexican Grill", "CHIPOTLE MEX GRIL"),
    ("CMG", "Chipotle Mexican Grill", "CMG MEXICAN GRILL"),
    ("CMG", "Chipotle Mexican Grill", "CHIPOTLE ONLINE"),
    # Netflix (NFLX)
    ("NFLX", "Netflix Inc.", "NETFLIX"),
    ("NFLX", "Netflix Inc.", "NETFLIX SUBSCRIPTION"),
    ("NFLX", "Netflix Inc.", "NETFLIX.COM"),
    ("NFLX", "Netflix Inc.", "NETFLIX INC"),
    ("NFLX", "Netflix Inc.", "NFLX DIGITAL"),
    ("NFLX", "Netflix Inc.", "NFLX.COM RECURRING"),
    # Amazon (AMZN)
    ("AMZN", "Amazon.com Inc.", "AMAZON.COM"),
    ("AMZN", "Amazon.com Inc.", "AMAZON RETAIL"),
    ("AMZN", "Amazon.com Inc.", "AMZN MKTP US"),
    ("AMZN", "Amazon.com Inc.", "AMZN DIGITAL"),
    ("AMZN", "Amazon.com Inc.", "PRIME VIDEO"),
]

# Minimum cosine similarity required to assign a ticker (filters out noise stores)
SIMILARITY_THRESHOLD = 0.55

US_STATES = {"NY", "IL", "TX", "WA", "FL", "MA", "CO", "CA"}
CITIES = {
    "NEW YORK",
    "CHICAGO",
    "AUSTIN",
    "SEATTLE",
    "MIAMI",
    "BOSTON",
    "DENVER",
    "SAN FRANCISCO",
    "LOS GATOS",
}



def clean_descriptor(text: str) -> str:
    """Strip store numbers, random transaction codes, and location noise."""
    s = text.upper()
    s = re.sub(r"\b(SQ|TST)\s*\*", " ", s)
    s = re.sub(r"\*[A-Z0-9]{6}\b", " ", s)
    s = re.sub(r"\b(RECURRING|RETAIL)\s+[A-Z0-9]{6}\b", r"\1", s)
    s = re.sub(r"#?\b\d+\b", " ", s)
    s = re.sub(r"[^A-Z0-9\s\.]", " ", s)
    for city in CITIES:
        s = re.sub(rf"\b{city}\b", " ", s)
    tokens = [t for t in s.split() if t not in US_STATES]
    return " ".join(tokens).strip()


def run_merchant_mapping(db_path: str = "data/warehouse.duckdb"):
    con = duckdb.connect(db_path)

    # 1. Fetch distinct raw merchant strings from clean staging table
    raw_merchants = con.execute("""
        SELECT DISTINCT merchant_raw
        FROM main.stg_transactions
    """).df()

    raw_merchants["merchant_clean"] = raw_merchants["merchant_raw"].apply(clean_descriptor)
    unique_patterns = raw_merchants["merchant_clean"].unique().tolist()

    print(f"Total distinct raw strings:         {len(raw_merchants):,}")
    print(f"Collapsed to unique clean patterns: {len(unique_patterns):,}")

    # 2. Vectorize reference catalog + messy patterns using Character N-Gram TF-IDF
    ref_texts = [item[2] for item in REFERENCE_CATALOG]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    all_vectors = vectorizer.fit_transform(ref_texts + unique_patterns)

    ref_vectors = all_vectors[: len(ref_texts)]
    pattern_vectors = all_vectors[len(ref_texts) :]

    # 3. Compute cosine similarity between every merchant pattern and our catalog
    sim_matrix = cosine_similarity(pattern_vectors, ref_vectors)

    pattern_map = []
    for pattern, sim_row in zip(unique_patterns, sim_matrix):
        best_idx = int(np.argmax(sim_row))
        score = float(sim_row[best_idx])
        ref_ticker, ref_company, _ = REFERENCE_CATALOG[best_idx]

        if score >= SIMILARITY_THRESHOLD:
            ticker = ref_ticker
            company = ref_company
        else:
            ticker = "UNMAPPED"
            company = "Unmapped / Other Merchant"

        pattern_map.append(
            {
                "merchant_clean": pattern,
                "ticker": ticker,
                "company_name": company,
                "match_confidence": round(score, 4),
            }
        )

    pattern_df = pd.DataFrame(pattern_map)
    mapping_df = raw_merchants.merge(pattern_df, on="merchant_clean", how="left")

    # 4. Save mapping table and enriched transactions table into DuckDB
    con.execute("CREATE OR REPLACE TABLE main.dim_merchant_mapping AS SELECT * FROM mapping_df")
    con.execute("""
        CREATE OR REPLACE TABLE main.fct_mapped_transactions AS
        SELECT
            t.transaction_id,
            t.txn_date,
            t.txn_year,
            t.txn_quarter_num,
            t.calendar_quarter,
            t.user_id,
            t.merchant_raw,
            m.merchant_clean,
            m.ticker,
            m.company_name,
            m.match_confidence,
            t.amount_usd,
            t.card_type,
            t.state
        FROM main.stg_transactions t
        LEFT JOIN main.dim_merchant_mapping m
            ON t.merchant_raw = m.merchant_raw
    """)

    # 5. Print verification summary
    summary = con.execute("""
        SELECT
            ticker,
            company_name,
            COUNT(*) AS txn_count,
            ROUND(SUM(amount_usd), 2) AS total_spend_usd,
            ROUND(AVG(match_confidence), 3) AS avg_confidence
        FROM main.fct_mapped_transactions
        GROUP BY ticker, company_name
        ORDER BY total_spend_usd DESC
    """).df()

    con.close()

    print("\n" + "=" * 75)
    print("NLP MERCHANT MAPPING SUMMARY (Char N-Gram Vectorization + Cosine Sim)")
    print("=" * 75)
    print(summary.to_string(index=False))

    print("\nSample Unmapped Noise Merchants (correctly rejected):")
    print(pattern_df[pattern_df["ticker"] == "UNMAPPED"].head(6).to_string(index=False))


if __name__ == "__main__":
    run_merchant_mapping()
