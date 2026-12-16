
WITH expected AS (

    SELECT
        JSON_VALUE(item, '$.scenario') AS scenario,
        JSON_VALUE(item, '$.search_id') AS search_id,
        JSON_VALUE(item, '$.prediction_id') AS prediction_id,

        SAFE_CAST(
            JSON_VALUE(item, '$.expected_y') AS INT64
        ) AS expected_y,

        JSON_VALUE(
            item, '$.expected_action'
        ) AS expected_action,

        JSON_VALUE(
            item, '$.expected_status'
        ) AS expected_status,

        SAFE_CAST(
            JSON_VALUE(item, '$.expected_revision') AS INT64
        ) AS expected_revision

    FROM UNNEST(
        JSON_QUERY_ARRAY(PARSE_JSON(@cases))
    ) AS item
),

actual AS (

    SELECT
        *,

        COUNT(*) OVER (
            PARTITION BY prediction_id
        ) AS row_count

    FROM `crispdmops-uvt-2026.ml_monitoring.customer_journey_v1`(
        TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 24 HOUR),
        CURRENT_TIMESTAMP()
    )
)

SELECT
    e.scenario,
    a.decision_action,
    a.outcome_status,
    a.outcome_revision,
    a.y AS actual_y,
    e.expected_y,
    a.label_observed,

    CASE
        WHEN a.prediction_id IS NOT NULL
         AND a.row_count = 1
         AND a.observation_kind = 'simulation'
         AND a.y IS NOT DISTINCT FROM e.expected_y
         AND a.decision_action IS NOT DISTINCT FROM e.expected_action
         AND a.outcome_status IS NOT DISTINCT FROM e.expected_status
         AND a.outcome_revision IS NOT DISTINCT FROM e.expected_revision
         AND a.label_observed = (e.expected_y IS NOT NULL)
        THEN 'PASS'
        ELSE 'FAIL'
    END AS test_result

FROM expected e

LEFT JOIN actual a
    ON a.prediction_id = e.prediction_id
   AND a.search_id = e.search_id

ORDER BY e.scenario;

