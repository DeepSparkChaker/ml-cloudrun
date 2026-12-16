
CREATE OR REPLACE TABLE FUNCTION
`crispdmops-uvt-2026.ml_monitoring.silver_events_v1`(
    window_start TIMESTAMP,
    window_end TIMESTAMP
)
AS (

WITH raw AS (

    SELECT
        'ml' AS event_stream,
        message_id,
        publish_time,
        data AS payload
    FROM `crispdmops-uvt-2026.ml_monitoring.predictions`
    WHERE publish_time >= window_start
      AND publish_time < window_end

    UNION ALL

    SELECT
        'business' AS event_stream,
        message_id,
        publish_time,
        data AS payload
    FROM `crispdmops-uvt-2026.ml_monitoring.business_events`
    WHERE publish_time >= window_start
      AND publish_time < window_end
),

typed AS (

    SELECT
        event_stream,
        message_id,
        publish_time,

        JSON_VALUE(payload, '$.event_type') AS event_type,

        CASE
            WHEN event_stream = 'ml'
                THEN JSON_VALUE(payload, '$.prediction_id')
            ELSE JSON_VALUE(payload, '$.event_id')
        END AS event_id,

        SAFE_CAST(
            JSON_VALUE(payload, '$.schema_version')
            AS INT64
        ) AS schema_version,

        SAFE_CAST(
            COALESCE(
                JSON_VALUE(payload, '$.occurred_at'),
                JSON_VALUE(payload, '$.predicted_at')
            ) AS TIMESTAMP
        ) AS event_at,

        JSON_VALUE(payload, '$.search_id') AS search_id,
        JSON_VALUE(payload, '$.customer_id') AS customer_id,
        JSON_VALUE(payload, '$.prediction_id') AS prediction_id,
        JSON_VALUE(payload, '$.decision_id') AS decision_id,
        JSON_VALUE(payload, '$.outcome_id') AS outcome_id,
        JSON_VALUE(payload, '$.impression_id') AS impression_id,

        JSON_VALUE(payload, '$.observation_kind')
            AS observation_kind,

        JSON_VALUE(payload, '$.source') AS prediction_source,
        JSON_VALUE(payload, '$.model_version') AS model_version,

        JSON_VALUE(payload, '$.sample_id') AS sample_id,
        JSON_VALUE(payload, '$.replay_run_id') AS replay_run_id,

        JSON_VALUE(payload, '$.action') AS action,
        JSON_VALUE(payload, '$.status') AS status,

        SAFE_CAST(
            JSON_VALUE(payload, '$.exposed') AS BOOL
        ) AS exposed,

        SAFE_CAST(
            JSON_VALUE(payload, '$.revision') AS INT64
        ) AS revision,

        SAFE_CAST(
            JSON_VALUE(payload, '$.y') AS INT64
        ) AS y,

        SAFE_CAST(
            JSON_VALUE(payload, '$.cvr') AS FLOAT64
        ) AS cvr,

        payload

    FROM raw
),

validated AS (

    SELECT
        *,

        CASE

            WHEN event_type IS NULL
                OR event_type NOT IN (
                    'prediction',
                    'search',
                    'impression',
                    'click',
                    'decision',
                    'outcome'
                )
                THEN 'unsupported_event_type'

            WHEN (event_stream = 'ml'
                  AND event_type != 'prediction')
                OR (event_stream = 'business'
                    AND event_type = 'prediction')
                THEN 'incorrect_event_stream'

            WHEN event_id IS NULL OR event_id = ''
                THEN 'missing_event_id'

            WHEN schema_version IS NULL
                OR schema_version NOT IN (1, 2)
                THEN 'unsupported_schema_version'

            WHEN event_at IS NULL
                THEN 'invalid_event_timestamp'

            WHEN event_stream = 'business'
                AND (
                    search_id IS NULL
                    OR customer_id IS NULL
                    OR COALESCE(observation_kind, '')
                        NOT IN ('simulation', 'live')
                )
                THEN 'missing_business_context'

            WHEN event_type = 'prediction'
                AND (
                    cvr IS NULL
                    OR NOT (cvr BETWEEN 0 AND 1)
                    OR model_version IS NULL
                )
                THEN 'invalid_prediction'

            WHEN prediction_source = 'replay'
                AND (
                    sample_id IS NULL
                    OR replay_run_id IS NULL
                )
                THEN 'missing_replay_identity'

            WHEN event_type IN (
                'impression', 'click', 'decision', 'outcome'
            )
                AND prediction_id IS NULL
                THEN 'missing_prediction_id'

            WHEN event_type IN ('decision', 'outcome')
                AND decision_id IS NULL
                THEN 'missing_decision_id'

            WHEN event_type = 'outcome'
                AND (
                    outcome_id IS NULL
                    OR revision IS NULL
                    OR revision < 1
                    OR COALESCE(status, '') NOT IN (
                        'pending',
                        'confirmed',
                        'declined',
                        'expired',
                        'not_exposed'
                    )
                )
                THEN 'invalid_outcome'

            WHEN event_type = 'outcome'
                AND y IS DISTINCT FROM (
                    CASE
                        WHEN status = 'confirmed' THEN 1
                        WHEN status IN ('declined', 'expired') THEN 0
                        ELSE NULL
                    END
                )
                THEN 'invalid_outcome_label'

            ELSE NULL

        END AS validation_error

    FROM typed
),

keyed AS (

    SELECT
        *,

        CASE
            WHEN validation_error IS NULL
                THEN CONCAT('event:', event_id)
            ELSE CONCAT('message:', message_id)
        END AS dedup_key

    FROM validated
)

SELECT
    * EXCEPT(dedup_key),

    validation_error IS NULL AS is_valid,

    COUNT(*) OVER (
        PARTITION BY event_stream, event_type, dedup_key
    ) AS delivery_count

FROM keyed

QUALIFY ROW_NUMBER() OVER (
    PARTITION BY event_stream, event_type, dedup_key
    ORDER BY publish_time, message_id
) = 1

);

