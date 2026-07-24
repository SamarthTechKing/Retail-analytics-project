-- ============================================================
-- Retail Customer Analytics — SQL Analysis Layer
-- Run against data/retail.db (SQLite)
-- Demonstrates: CTEs, window functions, RFM logic, cohort retention
-- ============================================================

-- 1. RFM (Recency, Frequency, Monetary) base table
-- Builds per-customer purchase behaviour as of the dataset's max order date
DROP VIEW IF EXISTS v_customer_rfm;
CREATE VIEW v_customer_rfm AS
WITH last_date AS (
    SELECT MAX(order_date) AS max_date FROM orders
),
customer_orders AS (
    SELECT
        o.customer_id,
        COUNT(DISTINCT o.order_id)                         AS frequency,
        SUM(o.order_total)                                  AS monetary,
        MAX(o.order_date)                                   AS last_order_date,
        CAST(julianday((SELECT max_date FROM last_date)) -
             julianday(MAX(o.order_date)) AS INTEGER)       AS recency_days
    FROM orders o
    GROUP BY o.customer_id
)
SELECT
    c.customer_id,
    c.region,
    c.acquisition_channel,
    c.loyalty_score,
    co.frequency,
    ROUND(co.monetary, 2)          AS monetary,
    co.recency_days,
    -- quintile scoring via window functions (5 = best)
    NTILE(5) OVER (ORDER BY co.recency_days DESC) AS r_score,
    NTILE(5) OVER (ORDER BY co.frequency ASC)     AS f_score,
    NTILE(5) OVER (ORDER BY co.monetary ASC)      AS m_score
FROM customers c
JOIN customer_orders co ON co.customer_id = c.customer_id;


-- 2. RFM segment labels
DROP VIEW IF EXISTS v_customer_segments;
CREATE VIEW v_customer_segments AS
SELECT
    *,
    (r_score + f_score + m_score) AS rfm_total,
    CASE
        WHEN r_score >= 4 AND f_score >= 4 AND m_score >= 4 THEN 'Champions'
        WHEN r_score >= 4 AND f_score >= 3                  THEN 'Loyal Customers'
        WHEN r_score >= 4 AND f_score <= 2                  THEN 'New / Promising'
        WHEN r_score <= 2 AND f_score >= 4                  THEN 'At Risk (High Value)'
        WHEN r_score <= 2 AND f_score <= 2                  THEN 'Churned / Lost'
        ELSE 'Needs Attention'
    END AS segment
FROM v_customer_rfm;


-- 3. Monthly cohort retention (classic cohort matrix using window functions)
DROP VIEW IF EXISTS v_cohort_retention;
CREATE VIEW v_cohort_retention AS
WITH first_purchase AS (
    SELECT customer_id, MIN(strftime('%Y-%m', order_date)) AS cohort_month
    FROM orders
    GROUP BY customer_id
),
order_months AS (
    SELECT
        o.customer_id,
        fp.cohort_month,
        strftime('%Y-%m', o.order_date) AS order_month,
        (CAST(strftime('%Y', o.order_date) AS INT) * 12 + CAST(strftime('%m', o.order_date) AS INT))
        - (CAST(substr(fp.cohort_month,1,4) AS INT) * 12 + CAST(substr(fp.cohort_month,6,2) AS INT))
        AS month_index
    FROM orders o
    JOIN first_purchase fp ON fp.customer_id = o.customer_id
)
SELECT
    cohort_month,
    month_index,
    COUNT(DISTINCT customer_id) AS active_customers
FROM order_months
GROUP BY cohort_month, month_index
ORDER BY cohort_month, month_index;


-- 4. Top 10% of customers by revenue contribution (Pareto check)
-- running total + window function to find cumulative revenue share
WITH ranked AS (
    SELECT
        customer_id,
        monetary,
        SUM(monetary) OVER (ORDER BY monetary DESC) AS running_total,
        SUM(monetary) OVER ()                        AS grand_total,
        ROW_NUMBER() OVER (ORDER BY monetary DESC)   AS rn,
        COUNT(*) OVER ()                              AS n
    FROM v_customer_rfm
)
SELECT
    ROUND(100.0 * COUNT(*) FILTER (WHERE running_total <= 0.8 * grand_total) / MAX(n), 1)
        AS pct_customers_driving_80pct_revenue
FROM ranked;


-- 5. Category-level profitability (margin %) with CTE
WITH item_margin AS (
    SELECT
        oi.order_id,
        oi.product_id,
        oi.line_revenue,
        p.category,
        (p.unit_price - p.unit_cost) * oi.quantity * (1 - oi.discount_pct) AS estimated_profit
    FROM order_items oi
    JOIN products p ON p.product_id = oi.product_id
)
SELECT
    category,
    ROUND(SUM(line_revenue), 2)        AS total_revenue,
    ROUND(SUM(estimated_profit), 2)    AS total_profit,
    ROUND(100.0 * SUM(estimated_profit) / SUM(line_revenue), 1) AS margin_pct
FROM item_margin
GROUP BY category
ORDER BY total_profit DESC;
