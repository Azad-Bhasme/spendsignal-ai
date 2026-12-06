"""
Stage 1.2: Realistic Messy Bank Card Transaction Generator for SpendSignal AI.

Generates 120,000 anonymized credit/debit card transactions (2023-2025) with:
- Realistic messy bank merchant strings (for Stage 4 AI/NLP ticker mapping)
- Realistic customer repeat behavior & seasonality (for Stage 5 Finance KPIs)
- Intentional DataOps defects: duplicates, negative amounts, null dates, and
  a 1-day vendor feed outage (for Stage 3 DataOps quality & anomaly checks)
"""

import os
import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

# Set seeds so results are reproducible
np.random.seed(42)
random.seed(42)

# 1. Define 5 real public companies + messy bank descriptor templates
MERCHANT_CONFIG = {
    "SBUX": {
        "weight": 0.22,
        "mean_amt": 8.50,
        "std_amt": 3.50,
        "growth_per_year": 0.06,
        "q4_boost": 1.08,
        "templates": [
            "SQ *STRBCKS #{store} {state}",
            "STARBUCKS STORE {store}",
            "SBUX MOBILE RELOAD {state}",
            "STARBUCKS COFFEE #{store}",
            "TST* STRBCKS {city} {state}",
        ],
    },
    "WMT": {
        "weight": 0.26,
        "mean_amt": 68.00,
        "std_amt": 32.00,
        "growth_per_year": 0.05,
        "q4_boost": 1.22,
        "templates": [
            "WM SUPRCTR #{store} {state}",
            "WAL-MART #{store} {city}",
            "WALMART.COM *{code}",
            "WMT GROCERY PICKUP {store}",
            "WALMART SUPERCENTER {state}",
        ],
    },
    "CMG": {
        "weight": 0.16,
        "mean_amt": 17.50,
        "std_amt": 6.00,
        "growth_per_year": 0.12,
        "q4_boost": 1.03,
        "templates": [
            "CHIPOTLE {store} {city} {state}",
            "CHIPOTLE ONLINE *{code}",
            "CMG MEXICAN GRILL #{store}",
            "SQ *CHIPOTLE {state}",
            "CHIPOTLE MEX GRIL {store}",
        ],
    },
    "NFLX": {
        "weight": 0.12,
        "mean_amt": 16.99,
        "std_amt": 3.00,
        "growth_per_year": 0.10,
        "q4_boost": 1.02,
        "templates": [
            "NFLX.COM*RECURRING {code}",
            "NETFLIX.COM LOS GATOS CA",
            "NETFLIX INC *{code}",
            "NETFLIX SUBSCRIPTION",
            "NFLX DIGITAL *{code}",
        ],
    },
    "AMZN": {
        "weight": 0.18,
        "mean_amt": 54.00,
        "std_amt": 28.00,
        "growth_per_year": 0.11,
        "q4_boost": 1.30,
        "templates": [
            "AMZN MKTP US*{code}",
            "AMAZON.COM*{code} SEATTLE WA",
            "AMZN DIGITAL*{code}",
            "PRIME VIDEO*{code}",
            "AMAZON RETAIL {code}",
        ],
    },
    "OTHER": {
        # Noise merchants (not in our 5 tracked stocks - tests AI precision!)
        "weight": 0.06,
        "mean_amt": 29.00,
        "std_amt": 18.00,
        "growth_per_year": 0.02,
        "q4_boost": 1.05,
        "templates": [
            "SHELL OIL {store} {state}",
            "LOCAL BAKERY {city} {state}",
            "JOES COFFEE SHOP {state}",
            "CITY PARKING METER {city}",
            "CORNER PHARMACY #{store}",
        ],
    },
}

CITIES_STATES = [
    ("NEW YORK", "NY"),
    ("CHICAGO", "IL"),
    ("AUSTIN", "TX"),
    ("SEATTLE", "WA"),
    ("MIAMI", "FL"),
    ("BOSTON", "MA"),
    ("DENVER", "CO"),
    ("SAN FRANCISCO", "CA"),
]


def random_code(length: int = 6) -> str:
    chars = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    return "".join(random.choices(chars, k=length))


def generate_transactions(n_rows: int = 120_000) -> pd.DataFrame:
    print(f"Generating {n_rows:,} realistic bank transactions (2023-2025)...")

    start_date = datetime(2023, 1, 1)
    total_days = (datetime(2025, 12, 31) - start_date).days

    # Pool of 8,000 repeat customers (lets us calculate retention cohorts!)
    customer_ids = [f"CUST_{i:05d}" for i in range(1, 8001)]
    merchants = list(MERCHANT_CONFIG.keys())
    weights = [MERCHANT_CONFIG[m]["weight"] for m in merchants]

    rows = []
    # Intentional DataOps trap: simulate a vendor feed outage on 2025-11-15
    outage_date = "2025-11-15"

    for i in range(1, n_rows + 1):
        day_offset = random.randint(0, total_days)
        txn_dt = start_date + timedelta(days=day_offset)
        date_str = txn_dt.strftime("%Y-%m-%d")

        # Drop 85% of transactions on the outage date to simulate a broken bank feed
        if date_str == outage_date and random.random() < 0.85:
            continue

        merchant_key = random.choices(merchants, weights=weights, k=1)[0]
        cfg = MERCHANT_CONFIG[merchant_key]

        # Apply realistic yearly growth & Q4 holiday seasonality to spend amount
        years_elapsed = (txn_dt.year - 2023) + (txn_dt.month - 1) / 12.0
        growth_factor = (1 + cfg["growth_per_year"]) ** years_elapsed
        q4_factor = cfg["q4_boost"] if txn_dt.month in (10, 11, 12) else 1.0

        # Calculate transaction dollar amount
        if merchant_key == "NFLX":
            amount = random.choice([6.99, 15.49, 22.99])
        else:
            raw_amt = np.random.normal(cfg["mean_amt"], cfg["std_amt"])
            amount = max(2.50, raw_amt) * growth_factor * q4_factor

        amount = round(float(amount), 2)

        # Build messy bank descriptor string
        city, state = random.choice(CITIES_STATES)
        template = random.choice(cfg["templates"])
        merchant_raw = template.format(
            store=random.randint(100, 9999),
            city=city,
            state=state,
            code=random_code(),
        )

        rows.append(
            {
                "transaction_id": f"TXN_{i:07d}",
                "transaction_date": date_str,
                "user_id": random.choice(customer_ids),
                "merchant_raw": merchant_raw,
                "amount_usd": amount,
                "card_type": random.choice(["CREDIT", "DEBIT"]),
                "state": state,
            }
        )

    df = pd.DataFrame(rows)

    # --- Inject Intentional DataOps Quality Defects ---
    # 1. Corrupt negative amounts (~0.2% of rows)
    neg_idx = df.sample(frac=0.002, random_state=1).index
    df.loc[neg_idx, "amount_usd"] = -9999.00

    # 2. Missing/null transaction dates (~0.1% of rows)
    null_idx = df.sample(frac=0.001, random_state=2).index
    df.loc[null_idx, "transaction_date"] = None

    # 3. Duplicate transaction rows (~0.4% of rows)
    dupes = df.sample(frac=0.004, random_state=3)
    df = pd.concat([df, dupes], ignore_index=True)

    # Shuffle rows so defects are spread naturally
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df


if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)
    df = generate_transactions(n_rows=120_000)

    output_path = "data/raw/raw_transactions.csv"
    df.to_csv(output_path, index=False)

    print(f"\nSaved {len(df):,} rows to {output_path}")
    print("\nSample of raw messy bank transactions:")
    print(df.head(8).to_string(index=False))
    print("\nIntentional DataOps traps planted:")
    print(f"  - Negative amounts: {(df['amount_usd'] < 0).sum()}")
    print(f"  - Missing dates:    {df['transaction_date'].isna().sum()}")
    print(f"  - Duplicate IDs:    {df['transaction_id'].duplicated().sum()}")
