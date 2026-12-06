WITH cleaned AS (
    SELECT
        TRIM(transaction_id) AS transaction_id,
        CAST(transaction_date AS DATE) AS txn_date,
        TRIM(user_id) AS user_id,
        UPPER(TRIM(merchant_raw)) AS merchant_raw,
        CAST(amount_usd AS DOUBLE) AS amount_usd,
        UPPER(TRIM(card_type)) AS card_type,
        UPPER(TRIM(state)) AS state
    FROM {{ source('raw_finance', 'raw_transactions') }}
    WHERE transaction_date IS NOT NULL
      AND amount_usd > 0
      AND amount_usd < 5000
),

deduped AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY transaction_id
            ORDER BY txn_date
        ) AS rn
    FROM cleaned
)

SELECT
    transaction_id,
    txn_date,
    EXTRACT(YEAR FROM txn_date) AS txn_year,
    EXTRACT(QUARTER FROM txn_date) AS txn_quarter_num,
    CAST(EXTRACT(YEAR FROM txn_date) AS VARCHAR)
        || '-Q'
        || CAST(EXTRACT(QUARTER FROM txn_date) AS VARCHAR) AS calendar_quarter,
    user_id,
    merchant_raw,
    amount_usd,
    card_type,
    state
FROM deduped
WHERE rn = 1
