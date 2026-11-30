-- Monthly retained / churned / reactivated / new users and repeat churners
WITH bounds AS (
    SELECT
        DATE_TRUNC(
            'month',
            LEAST(
                (SELECT MIN(start_date) FROM subscriptions),
                (SELECT MIN(month) - INTERVAL 1 MONTH FROM report_months)
            )
        )::DATE AS min_month,
        DATE_TRUNC(
            'month',
            GREATEST(
                (SELECT MAX(COALESCE(end_date, start_date)) FROM subscriptions),
                (SELECT MAX(month) FROM report_months)
            )
        )::DATE AS max_month
),
months AS (
    SELECT
        gs::DATE AS month_start,
        (gs + INTERVAL 1 MONTH - INTERVAL 1 DAY)::DATE AS month_end
    FROM bounds,
         GENERATE_SERIES(min_month, max_month, INTERVAL 1 MONTH) AS t(gs)
),
users AS (
    SELECT DISTINCT user_id
    FROM subscriptions
),
user_month_active AS (
    SELECT
        u.user_id,
        m.month_start,
        CASE
            WHEN EXISTS (
                SELECT 1
                FROM subscriptions s
                WHERE s.user_id = u.user_id
                  AND s.start_date <= m.month_end
                  AND (s.end_date IS NULL OR s.end_date >= m.month_start)
            ) THEN 1
            ELSE 0
        END AS is_active
    FROM users u
    CROSS JOIN months m
),
user_month_history AS (
    SELECT
        user_id,
        month_start,
        is_active,
        COALESCE(LAG(is_active, 1) OVER (PARTITION BY user_id ORDER BY month_start), 0) AS prev_active,
        COALESCE(
            MAX(is_active) OVER (
                PARTITION BY user_id
                ORDER BY month_start
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ),
            0
        ) AS ever_active_before_curr
    FROM user_month_active
),
user_month_prev_history AS (
    SELECT
        user_id,
        month_start,
        is_active,
        prev_active,
        ever_active_before_curr,
        COALESCE(LAG(ever_active_before_curr, 1) OVER (PARTITION BY user_id ORDER BY month_start), 0) AS ever_active_before_prev
    FROM user_month_history
),
user_month_events AS (
    SELECT
        user_id,
        month_start,
        prev_active,
        CASE WHEN prev_active = 1 AND is_active = 1 THEN 1 ELSE 0 END AS is_retained,
        CASE WHEN prev_active = 1 AND is_active = 0 THEN 1 ELSE 0 END AS is_churned,
        CASE WHEN is_active = 1 AND prev_active = 0 AND ever_active_before_prev = 1 THEN 1 ELSE 0 END AS is_reactivated,
        CASE WHEN is_active = 1 AND ever_active_before_curr = 0 THEN 1 ELSE 0 END AS is_new
    FROM user_month_prev_history
),
user_month_repeat_churn AS (
    SELECT
        user_id,
        month_start,
        prev_active,
        is_retained,
        is_churned,
        is_reactivated,
        is_new,
        CASE
            WHEN is_churned = 1
             AND COALESCE(
                 MAX(is_churned) OVER (
                     PARTITION BY user_id
                     ORDER BY month_start
                     ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                 ),
                 0
             ) = 1 THEN 1
            ELSE 0
        END AS is_repeat_churner
    FROM user_month_events
),
monthly_metrics AS (
    SELECT
        month_start,
        SUM(is_retained)::INTEGER AS retained,
        SUM(is_churned)::INTEGER AS churned,
        SUM(is_reactivated)::INTEGER AS reactivated,
        SUM(is_new)::INTEGER AS new_users,
        SUM(prev_active)::INTEGER AS prev_active_count,
        SUM(is_repeat_churner)::INTEGER AS repeat_churners
    FROM user_month_repeat_churn
    GROUP BY month_start
)
SELECT
    STRFTIME(rm.month, '%Y-%m') AS month,
    COALESCE(mm.retained, 0) AS retained,
    COALESCE(mm.churned, 0) AS churned,
    COALESCE(mm.reactivated, 0) AS reactivated,
    COALESCE(mm.new_users, 0) AS new_users,
    CASE
        WHEN COALESCE(mm.prev_active_count, 0) = 0 THEN NULL
        ELSE ROUND(mm.churned::DOUBLE / mm.prev_active_count, 4)
    END AS churn_rate,
    COALESCE(mm.repeat_churners, 0) AS repeat_churners
FROM report_months rm
LEFT JOIN monthly_metrics mm
  ON mm.month_start = DATE_TRUNC('month', rm.month)::DATE
ORDER BY rm.month;