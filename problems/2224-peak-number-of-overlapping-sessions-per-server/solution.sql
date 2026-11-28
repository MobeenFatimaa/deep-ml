-- Busiest moment per server
WITH events AS (
    SELECT
        server_id,
        start_time AS event_time,
        1 AS delta
    FROM sessions
    UNION ALL
    SELECT
        server_id,
        end_time AS event_time,
        -1 AS delta
    FROM sessions
),
running_counts AS (
    SELECT
        server_id,
        event_time,
        SUM(delta) OVER (
            PARTITION BY server_id
            ORDER BY event_time ASC, delta ASC
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS concurrent_sessions
    FROM events
),
ranked AS (
    SELECT
        server_id,
        concurrent_sessions AS peak_concurrent,
        event_time AS peak_start,
        ROW_NUMBER() OVER (
            PARTITION BY server_id
            ORDER BY concurrent_sessions DESC, event_time ASC
        ) AS rn
    FROM running_counts
)
SELECT
    server_id,
    peak_concurrent,
    peak_start
FROM ranked
WHERE rn = 1;