-- RetailLens queries in BigQuery Standard SQL (dataset: retaillens, table: orders)

-- Monthly revenue with month-on-month growth
WITH monthly AS (
  SELECT month, ROUND(SUM(revenue), 2) AS revenue
  FROM `retaillens.orders`
  GROUP BY month
)
SELECT month, revenue,
       ROUND(SAFE_DIVIDE(revenue - LAG(revenue) OVER (ORDER BY month),
                         LAG(revenue) OVER (ORDER BY month)) * 100, 1) AS mom_growth_pct
FROM monthly
ORDER BY month;

-- Revenue and return rate by category
SELECT category, COUNT(*) AS orders, ROUND(SUM(revenue), 2) AS revenue,
       ROUND(AVG(returned_flag) * 100, 2) AS return_rate_pct
FROM `retaillens.orders`
GROUP BY category
ORDER BY revenue DESC;

-- City delivery performance
SELECT customer_city, ROUND(AVG(delivery_days), 2) AS avg_delivery_days,
       ROUND(AVG(rating), 2) AS avg_rating, COUNT(*) AS orders
FROM `retaillens.orders`
WHERE customer_city != 'Unknown'
GROUP BY customer_city
ORDER BY avg_delivery_days;
