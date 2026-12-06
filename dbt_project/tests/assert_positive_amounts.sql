-- Custom DataOps test: fails if ANY transaction in stg_transactions has amount <= 0
SELECT
    transaction_id,
    amount_usd
FROM {{ ref('stg_transactions') }}
WHERE amount_usd <= 0
