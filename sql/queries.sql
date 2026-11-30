-- RetailLens - SQL analysis (Week 3)
-- Runs on SQLite (data/processed/retaillens.db, table: orders).
-- Each query starts with a "-- name:" line that sql_analysis.py uses to save results.

-- name: q1_overall_kpis
SELECT COUNT(*)                        AS orders,
       COUNT(DISTINCT customer_id)     AS customers,
       ROUND(SUM(revenue), 2)          AS revenue,
       ROUND(AVG(revenue), 2)          AS avg_order_value,
       ROUND(100.0 * AVG(returned_flag), 2) AS return_rate_pct
FROM orders;

-- name: q2_revenue_by_category
SELECT category,
       COUNT(*)               AS orders,
       ROUND(SUM(revenue), 2) AS revenue,
       ROUND(AVG(revenue), 2) AS avg_order_value
FROM orders
GROUP BY category
ORDER BY revenue DESC;

-- name: q3_monthly_revenue_with_growth
WITH monthly AS (
    SELECT month, ROUND(SUM(revenue), 2) AS revenue
    FROM orders GROUP BY month
)
SELECT month, revenue,
       LAG(revenue) OVER (ORDER BY month) AS prev_month,
       ROUND(100.0 * (revenue - LAG(revenue) OVER (ORDER BY month))
             / LAG(revenue) OVER (ORDER BY month), 1) AS mom_growth_pct
FROM monthly
ORDER BY month;

-- name: q4_top_products_per_category
SELECT category, product, revenue, rank_in_category
FROM (
    SELECT category, product, ROUND(SUM(revenue), 2) AS revenue,
           RANK() OVER (PARTITION BY category ORDER BY SUM(revenue) DESC) AS rank_in_category
    FROM orders GROUP BY category, product
)
WHERE rank_in_category = 1
ORDER BY revenue DESC;

-- name: q5_city_performance
SELECT customer_city AS city,
       COUNT(*) AS orders,
       ROUND(SUM(revenue), 2) AS revenue,
       ROUND(AVG(delivery_days), 2) AS avg_delivery_days,
       ROUND(AVG(rating), 2) AS avg_rating
FROM orders
WHERE customer_city <> 'Unknown'
GROUP BY customer_city
ORDER BY revenue DESC;

-- name: q6_repeat_customers
SELECT CASE WHEN n_orders = 1 THEN '1 order'
            WHEN n_orders BETWEEN 2 AND 5 THEN '2-5 orders'
            WHEN n_orders BETWEEN 6 AND 15 THEN '6-15 orders'
            ELSE '16+ orders' END AS bucket,
       COUNT(*) AS customers,
       ROUND(SUM(spend), 2) AS revenue
FROM (SELECT customer_id, COUNT(*) AS n_orders, SUM(revenue) AS spend
      FROM orders GROUP BY customer_id)
GROUP BY bucket
ORDER BY MIN(n_orders);

-- name: q7_payment_return_rate
SELECT payment_method,
       COUNT(*) AS orders,
       ROUND(100.0 * AVG(returned_flag), 2) AS return_rate_pct
FROM orders
GROUP BY payment_method
ORDER BY return_rate_pct DESC;

-- name: q8_top10_customers
SELECT customer_id, customer_city AS city, COUNT(*) AS orders, ROUND(SUM(revenue), 2) AS total_spend
FROM orders
GROUP BY customer_id
ORDER BY total_spend DESC
LIMIT 10;

-- name: q9_festive_vs_regular
SELECT CASE WHEN is_festive = 1 THEN 'Festive (Oct-Nov)' ELSE 'Rest of year' END AS season,
       COUNT(DISTINCT order_date) AS days,
       COUNT(*) AS orders,
       ROUND(1.0 * COUNT(*) / COUNT(DISTINCT order_date), 1) AS orders_per_day,
       ROUND(AVG(discount_pct), 1) AS avg_discount_pct
FROM orders
GROUP BY season;
