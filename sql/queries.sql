
-- ============================================
-- Q1: REVENUE BY PLAN
-- ============================================

SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS avg_recharge,
    COUNT(DISTINCT r.subscriber_id) AS unique_subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE LOWER(r.status) = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;


-- ============================================
-- Q2: SUBSCRIBERS WHO NEVER SUCCESSFULLY RECHARGED
-- ============================================

SELECT
    s.subscriber_id,
    s.city,
    s.tenure_months,
    s.plan_id
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND LOWER(r.status) = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;


-- ============================================
-- Q3: RANKING WITHIN EACH CITY
-- ============================================

WITH subscriber_revenue AS (

    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total
    FROM subscribers s
    INNER JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
    WHERE LOWER(r.status) = 'success'
    GROUP BY s.subscriber_id, s.city
),

ranked_subscribers AS (

    SELECT
        subscriber_id,
        city,
        total,

        RANK() OVER (
            PARTITION BY city
            ORDER BY total DESC
        ) AS rank_position,

        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY total DESC
        ) AS dense_rank_position,

        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY total DESC, subscriber_id
        ) AS row_number_position

    FROM subscriber_revenue
)

SELECT *
FROM ranked_subscribers
ORDER BY city, row_number_position;


-- ============================================
-- Q4: RUNNING RECHARGE TOTAL
-- ============================================

SELECT
    recharge_id,
    subscriber_id,
    recharge_date,
    amount_inr,

    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING
        AND CURRENT ROW
    ) AS running_total

FROM recharges
WHERE subscriber_id = 'TP00010'
AND LOWER(status) = 'success'
ORDER BY recharge_date, recharge_id;
