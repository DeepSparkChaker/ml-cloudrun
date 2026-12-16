
DECLARE window_start TIMESTAMP DEFAULT
    TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 7 DAY);

DECLARE window_end TIMESTAMP DEFAULT
    TIMESTAMP_ADD(CURRENT_TIMESTAMP(), INTERVAL 1 DAY);

DECLARE late_time TIMESTAMP;

CREATE TEMP TABLE base_predictions AS
SELECT data, message_id, publish_time
FROM `crispdmops-uvt-2026.ml_monitoring.predictions`
WHERE publish_time >= window_start
  AND publish_time < window_end
  AND JSON_VALUE(data, '$.search_id') = @search_id;

CREATE TEMP TABLE base_business AS
SELECT data, message_id, publish_time
FROM `crispdmops-uvt-2026.ml_monitoring.business_events`
WHERE publish_time >= window_start
  AND publish_time < window_end
  AND JSON_VALUE(data, '$.search_id') = @search_id;

ASSERT (
    SELECT COUNT(*) > 0 FROM base_predictions
) AS 'Missing original prediction fixture';

ASSERT (
    SELECT COUNTIF(
        JSON_VALUE(data, '$.event_type') = 'outcome'
        AND JSON_VALUE(data, '$.revision') = '2'
        AND JSON_VALUE(data, '$.status') = 'confirmed'
    ) > 0
    FROM base_business
) AS 'Missing confirmed outcome fixture';

SET late_time = (
    SELECT TIMESTAMP_ADD(MAX(publish_time), INTERVAL 1 SECOND)
    FROM base_business
);

-- Scenario 1: duplicate prediction
CREATE TEMP TABLE retry_predictions AS
SELECT * FROM base_predictions
UNION ALL
SELECT
    data,
    CONCAT('retry-', message_id),
    late_time
FROM (
    SELECT *
    FROM base_predictions
    ORDER BY publish_time, message_id
    LIMIT 1
);

-- Scenario 1: late pending outcome and duplicate delivery
CREATE TEMP TABLE retry_business AS
SELECT
    data,
    message_id,
    IF(
        JSON_VALUE(data, '$.event_type') = 'outcome'
        AND JSON_VALUE(data, '$.revision') = '1',
        late_time,
        publish_time
    ) AS publish_time
FROM base_business

UNION ALL

SELECT
    data,
    CONCAT('retry-', message_id),
    TIMESTAMP_ADD(late_time, INTERVAL 1 SECOND)
FROM (
    SELECT *
    FROM base_business
    WHERE JSON_VALUE(data, '$.event_type') = 'outcome'
      AND JSON_VALUE(data, '$.revision') = '1'
    ORDER BY publish_time, message_id
    LIMIT 1
);

-- Scenario 2: original prediction publication lost
CREATE TEMP TABLE fallback_predictions AS
SELECT * FROM base_predictions WHERE FALSE;

-- Original search and decision events also lost
CREATE TEMP TABLE fallback_business AS
SELECT *
FROM base_business
WHERE JSON_VALUE(data, '$.event_type')
    NOT IN ('search', 'decision');

CREATE TEMP TABLE retry_silver AS
WITH raw AS (

    SELECT
        'ml' AS event_stream,
        message_id,
        publish_time,
        data AS payload
    FROM _SESSION.retry_predictions
    WHERE publish_time >= window_start
      AND publish_time < window_end

    UNION ALL

    SELECT
        'business' AS event_stream,
        message_id,
        publish_time,
        data AS payload
    FROM _SESSION.retry_business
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
) = 1;

CREATE TEMP TABLE retry_journey AS
WITH events AS (

    SELECT *
    FROM _SESSION.retry_silver
    WHERE is_valid
),

-- 1. Recover decisions from direct events or outcome snapshots.

decision_candidates AS (

    SELECT
        prediction_id,
        search_id,
        customer_id,
        observation_kind,
        decision_id,
        event_id,
        publish_time,

        CASE
            WHEN event_type = 'decision' THEN payload
            ELSE JSON_QUERY(payload, '$.decision')
        END AS decision_payload,

        CASE
            WHEN event_type = 'decision' THEN 'decision_event'
            ELSE 'outcome_snapshot'
        END AS decision_origin

    FROM events
    WHERE event_type IN ('decision', 'outcome')
      AND schema_version = 2
),

decisions AS (

    SELECT
        *,

        COUNT(DISTINCT decision_id) OVER (
            PARTITION BY prediction_id, search_id,
                         customer_id, observation_kind
        ) AS decision_count

    FROM decision_candidates

    WHERE JSON_VALUE(decision_payload, '$.decision_id') = decision_id
      AND JSON_VALUE(decision_payload, '$.prediction_id') = prediction_id
      AND JSON_VALUE(decision_payload, '$.search_id') = search_id
      AND JSON_VALUE(decision_payload, '$.customer_id') = customer_id
      AND JSON_VALUE(decision_payload, '$.observation_kind')
          = observation_kind

    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY prediction_id, search_id,
                     customer_id, observation_kind
        ORDER BY
            IF(decision_origin = 'decision_event', 0, 1),
            publish_time,
            event_id
    ) = 1
),

-- 2. Recover predictions from durable snapshots if needed.

prediction_candidates AS (

    SELECT
        prediction_id,
        search_id,
        customer_id,
        observation_kind,
        payload AS prediction_payload,
        'prediction_event' AS prediction_origin,
        publish_time,
        event_id

    FROM events
    WHERE event_type = 'prediction'
      AND prediction_source = 'interactive'
      AND search_id IS NOT NULL
      AND customer_id IS NOT NULL
      AND observation_kind IN ('simulation', 'live')

    UNION ALL

    SELECT
        prediction_id,
        search_id,
        customer_id,
        observation_kind,
        JSON_QUERY(decision_payload, '$.prediction'),
        'decision_snapshot',
        publish_time,
        event_id

    FROM decisions

    WHERE JSON_VALUE(
        decision_payload, '$.prediction.prediction_id'
    ) = prediction_id
    AND JSON_VALUE(
        decision_payload, '$.prediction.search_id'
    ) = search_id
    AND JSON_VALUE(
        decision_payload, '$.prediction.customer_id'
    ) = customer_id
    AND JSON_VALUE(
        decision_payload, '$.prediction.observation_kind'
    ) = observation_kind
    AND JSON_VALUE(
        decision_payload, '$.prediction.source'
    ) = 'interactive'
),

predictions AS (

    SELECT *
    FROM prediction_candidates

    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY prediction_id
        ORDER BY
            IF(prediction_origin = 'prediction_event', 0, 1),
            publish_time,
            event_id
    ) = 1
),

-- 3. Complete search context.

searches AS (

    SELECT
        search_id,
        customer_id,
        observation_kind,
        JSON_QUERY(payload, '$.context') AS context

    FROM events
    WHERE event_type = 'search'

    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY search_id, customer_id, observation_kind
        ORDER BY publish_time, event_id
    ) = 1
),

-- 4. Aggregate behavioral events BEFORE joining.

behavior AS (

    SELECT
        prediction_id,
        search_id,
        customer_id,
        observation_kind,

        COUNTIF(event_type = 'impression') AS impressions,
        COUNTIF(event_type = 'click') AS clicks,

        COUNTIF(
            event_type = 'click'
            AND action = 'request_recommendation'
        ) AS recommendation_requests

    FROM events
    WHERE event_type IN ('impression', 'click')

    GROUP BY 1, 2, 3, 4
),

-- 5. Select the most recent outcome revision.

outcomes AS (

    SELECT *
    FROM events
    WHERE event_type = 'outcome'

    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY prediction_id, search_id,
                     customer_id, observation_kind, decision_id
        ORDER BY revision DESC, event_at DESC, event_id DESC
    ) = 1
),

-- 6. Assemble the customer journey.

journey AS (

    SELECT

        p.prediction_id,
        p.search_id,
        p.customer_id,
        p.observation_kind,

        SAFE_CAST(
            JSON_VALUE(p.prediction_payload, '$.predicted_at')
            AS TIMESTAMP
        ) AS predicted_at,

        JSON_VALUE(
            p.prediction_payload, '$.model_version'
        ) AS model_version,

        JSON_VALUE(
            p.prediction_payload, '$.artifact_sha256'
        ) AS artifact_sha256,

        JSON_VALUE(
            p.prediction_payload, '$.contract_version'
        ) AS contract_version,

        SAFE_CAST(
            JSON_VALUE(p.prediction_payload, '$.cvr')
            AS FLOAT64
        ) AS cvr,

        SAFE_CAST(
            JSON_VALUE(p.prediction_payload, '$.inference_ms')
            AS FLOAT64
        ) AS inference_ms,

        -- Full business features, independent of the model.

        COALESCE(
            s.context,
            JSON_QUERY(d.decision_payload, '$.search.context')
        ) AS business_context,

        -- All ML input features and exact model input columns.

        JSON_QUERY(
            p.prediction_payload, '$.features'
        ) AS ml_features,

        JSON_VALUE_ARRAY(
            p.prediction_payload, '$.model_input_columns'
        ) AS model_input_columns,

        -- Data provenance.

        p.prediction_origin,
        d.decision_origin,

        CASE
            WHEN s.context IS NOT NULL THEN 'search_event'
            WHEN JSON_QUERY(
                d.decision_payload, '$.search.context'
            ) IS NOT NULL THEN 'decision_snapshot'
            ELSE 'missing'
        END AS context_origin,

        -- Behavioral metrics.

        COALESCE(b.impressions, 0) AS impressions,
        COALESCE(b.clicks, 0) AS clicks,

        COALESCE(
            b.recommendation_requests, 0
        ) AS recommendation_requests,

        -- Business decision.

        d.decision_id,
        COALESCE(d.decision_count, 0) AS decision_count,

        CASE WHEN d.decision_count = 1 THEN
            JSON_VALUE(d.decision_payload, '$.action')
        END AS decision_action,

        CASE WHEN d.decision_count = 1 THEN
            SAFE_CAST(
                JSON_VALUE(d.decision_payload, '$.exposed')
                AS BOOL
            )
        END AS exposed,

        -- Latest observed outcome.

        o.outcome_id,
        o.revision AS outcome_revision,
        o.status AS outcome_status,
        o.event_at AS outcome_at,
        o.y,

        -- Financial information in minor currency units.

        JSON_VALUE(
            o.payload, '$.financials.currency'
        ) AS currency,

        SAFE_CAST(
            JSON_VALUE(o.payload, '$.financials.action_cost_minor')
            AS INT64
        ) AS action_cost_minor,

        SAFE_CAST(
            JSON_VALUE(o.payload, '$.financials.conversion_value_minor')
            AS INT64
        ) AS conversion_value_minor,

        SAFE_CAST(
            JSON_VALUE(o.payload, '$.financials.conversion_cost_minor')
            AS INT64
        ) AS conversion_cost_minor

    FROM predictions p

    LEFT JOIN searches s
        USING (search_id, customer_id, observation_kind)

    LEFT JOIN decisions d
        USING (
            prediction_id, search_id,
            customer_id, observation_kind
        )

    LEFT JOIN behavior b
        USING (
            prediction_id, search_id,
            customer_id, observation_kind
        )

    LEFT JOIN outcomes o
        ON o.prediction_id = p.prediction_id
       AND o.search_id = p.search_id
       AND o.customer_id = p.customer_id
       AND o.observation_kind = p.observation_kind
       AND o.decision_id = d.decision_id
       AND d.decision_count = 1
)

SELECT
    * EXCEPT(y),

    CASE
        WHEN exposed IS TRUE
         AND outcome_status IN ('confirmed', 'declined', 'expired')
        THEN y
        ELSE NULL
    END AS y,

    exposed IS TRUE
        AND COALESCE(
            outcome_status IN ('confirmed', 'declined', 'expired'),
            FALSE
        )
        AND y IS NOT NULL AS label_observed,

    conversion_value_minor
        - action_cost_minor
        - conversion_cost_minor AS net_value_minor

FROM journey;

CREATE TEMP TABLE fallback_silver AS
WITH raw AS (

    SELECT
        'ml' AS event_stream,
        message_id,
        publish_time,
        data AS payload
    FROM _SESSION.fallback_predictions
    WHERE publish_time >= window_start
      AND publish_time < window_end

    UNION ALL

    SELECT
        'business' AS event_stream,
        message_id,
        publish_time,
        data AS payload
    FROM _SESSION.fallback_business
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
) = 1;

CREATE TEMP TABLE fallback_journey AS
WITH events AS (

    SELECT *
    FROM _SESSION.fallback_silver
    WHERE is_valid
),

-- 1. Recover decisions from direct events or outcome snapshots.

decision_candidates AS (

    SELECT
        prediction_id,
        search_id,
        customer_id,
        observation_kind,
        decision_id,
        event_id,
        publish_time,

        CASE
            WHEN event_type = 'decision' THEN payload
            ELSE JSON_QUERY(payload, '$.decision')
        END AS decision_payload,

        CASE
            WHEN event_type = 'decision' THEN 'decision_event'
            ELSE 'outcome_snapshot'
        END AS decision_origin

    FROM events
    WHERE event_type IN ('decision', 'outcome')
      AND schema_version = 2
),

decisions AS (

    SELECT
        *,

        COUNT(DISTINCT decision_id) OVER (
            PARTITION BY prediction_id, search_id,
                         customer_id, observation_kind
        ) AS decision_count

    FROM decision_candidates

    WHERE JSON_VALUE(decision_payload, '$.decision_id') = decision_id
      AND JSON_VALUE(decision_payload, '$.prediction_id') = prediction_id
      AND JSON_VALUE(decision_payload, '$.search_id') = search_id
      AND JSON_VALUE(decision_payload, '$.customer_id') = customer_id
      AND JSON_VALUE(decision_payload, '$.observation_kind')
          = observation_kind

    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY prediction_id, search_id,
                     customer_id, observation_kind
        ORDER BY
            IF(decision_origin = 'decision_event', 0, 1),
            publish_time,
            event_id
    ) = 1
),

-- 2. Recover predictions from durable snapshots if needed.

prediction_candidates AS (

    SELECT
        prediction_id,
        search_id,
        customer_id,
        observation_kind,
        payload AS prediction_payload,
        'prediction_event' AS prediction_origin,
        publish_time,
        event_id

    FROM events
    WHERE event_type = 'prediction'
      AND prediction_source = 'interactive'
      AND search_id IS NOT NULL
      AND customer_id IS NOT NULL
      AND observation_kind IN ('simulation', 'live')

    UNION ALL

    SELECT
        prediction_id,
        search_id,
        customer_id,
        observation_kind,
        JSON_QUERY(decision_payload, '$.prediction'),
        'decision_snapshot',
        publish_time,
        event_id

    FROM decisions

    WHERE JSON_VALUE(
        decision_payload, '$.prediction.prediction_id'
    ) = prediction_id
    AND JSON_VALUE(
        decision_payload, '$.prediction.search_id'
    ) = search_id
    AND JSON_VALUE(
        decision_payload, '$.prediction.customer_id'
    ) = customer_id
    AND JSON_VALUE(
        decision_payload, '$.prediction.observation_kind'
    ) = observation_kind
    AND JSON_VALUE(
        decision_payload, '$.prediction.source'
    ) = 'interactive'
),

predictions AS (

    SELECT *
    FROM prediction_candidates

    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY prediction_id
        ORDER BY
            IF(prediction_origin = 'prediction_event', 0, 1),
            publish_time,
            event_id
    ) = 1
),

-- 3. Complete search context.

searches AS (

    SELECT
        search_id,
        customer_id,
        observation_kind,
        JSON_QUERY(payload, '$.context') AS context

    FROM events
    WHERE event_type = 'search'

    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY search_id, customer_id, observation_kind
        ORDER BY publish_time, event_id
    ) = 1
),

-- 4. Aggregate behavioral events BEFORE joining.

behavior AS (

    SELECT
        prediction_id,
        search_id,
        customer_id,
        observation_kind,

        COUNTIF(event_type = 'impression') AS impressions,
        COUNTIF(event_type = 'click') AS clicks,

        COUNTIF(
            event_type = 'click'
            AND action = 'request_recommendation'
        ) AS recommendation_requests

    FROM events
    WHERE event_type IN ('impression', 'click')

    GROUP BY 1, 2, 3, 4
),

-- 5. Select the most recent outcome revision.

outcomes AS (

    SELECT *
    FROM events
    WHERE event_type = 'outcome'

    QUALIFY ROW_NUMBER() OVER (
        PARTITION BY prediction_id, search_id,
                     customer_id, observation_kind, decision_id
        ORDER BY revision DESC, event_at DESC, event_id DESC
    ) = 1
),

-- 6. Assemble the customer journey.

journey AS (

    SELECT

        p.prediction_id,
        p.search_id,
        p.customer_id,
        p.observation_kind,

        SAFE_CAST(
            JSON_VALUE(p.prediction_payload, '$.predicted_at')
            AS TIMESTAMP
        ) AS predicted_at,

        JSON_VALUE(
            p.prediction_payload, '$.model_version'
        ) AS model_version,

        JSON_VALUE(
            p.prediction_payload, '$.artifact_sha256'
        ) AS artifact_sha256,

        JSON_VALUE(
            p.prediction_payload, '$.contract_version'
        ) AS contract_version,

        SAFE_CAST(
            JSON_VALUE(p.prediction_payload, '$.cvr')
            AS FLOAT64
        ) AS cvr,

        SAFE_CAST(
            JSON_VALUE(p.prediction_payload, '$.inference_ms')
            AS FLOAT64
        ) AS inference_ms,

        -- Full business features, independent of the model.

        COALESCE(
            s.context,
            JSON_QUERY(d.decision_payload, '$.search.context')
        ) AS business_context,

        -- All ML input features and exact model input columns.

        JSON_QUERY(
            p.prediction_payload, '$.features'
        ) AS ml_features,

        JSON_VALUE_ARRAY(
            p.prediction_payload, '$.model_input_columns'
        ) AS model_input_columns,

        -- Data provenance.

        p.prediction_origin,
        d.decision_origin,

        CASE
            WHEN s.context IS NOT NULL THEN 'search_event'
            WHEN JSON_QUERY(
                d.decision_payload, '$.search.context'
            ) IS NOT NULL THEN 'decision_snapshot'
            ELSE 'missing'
        END AS context_origin,

        -- Behavioral metrics.

        COALESCE(b.impressions, 0) AS impressions,
        COALESCE(b.clicks, 0) AS clicks,

        COALESCE(
            b.recommendation_requests, 0
        ) AS recommendation_requests,

        -- Business decision.

        d.decision_id,
        COALESCE(d.decision_count, 0) AS decision_count,

        CASE WHEN d.decision_count = 1 THEN
            JSON_VALUE(d.decision_payload, '$.action')
        END AS decision_action,

        CASE WHEN d.decision_count = 1 THEN
            SAFE_CAST(
                JSON_VALUE(d.decision_payload, '$.exposed')
                AS BOOL
            )
        END AS exposed,

        -- Latest observed outcome.

        o.outcome_id,
        o.revision AS outcome_revision,
        o.status AS outcome_status,
        o.event_at AS outcome_at,
        o.y,

        -- Financial information in minor currency units.

        JSON_VALUE(
            o.payload, '$.financials.currency'
        ) AS currency,

        SAFE_CAST(
            JSON_VALUE(o.payload, '$.financials.action_cost_minor')
            AS INT64
        ) AS action_cost_minor,

        SAFE_CAST(
            JSON_VALUE(o.payload, '$.financials.conversion_value_minor')
            AS INT64
        ) AS conversion_value_minor,

        SAFE_CAST(
            JSON_VALUE(o.payload, '$.financials.conversion_cost_minor')
            AS INT64
        ) AS conversion_cost_minor

    FROM predictions p

    LEFT JOIN searches s
        USING (search_id, customer_id, observation_kind)

    LEFT JOIN decisions d
        USING (
            prediction_id, search_id,
            customer_id, observation_kind
        )

    LEFT JOIN behavior b
        USING (
            prediction_id, search_id,
            customer_id, observation_kind
        )

    LEFT JOIN outcomes o
        ON o.prediction_id = p.prediction_id
       AND o.search_id = p.search_id
       AND o.customer_id = p.customer_id
       AND o.observation_kind = p.observation_kind
       AND o.decision_id = d.decision_id
       AND d.decision_count = 1
)

SELECT
    * EXCEPT(y),

    CASE
        WHEN exposed IS TRUE
         AND outcome_status IN ('confirmed', 'declined', 'expired')
        THEN y
        ELSE NULL
    END AS y,

    exposed IS TRUE
        AND COALESCE(
            outcome_status IN ('confirmed', 'declined', 'expired'),
            FALSE
        )
        AND y IS NOT NULL AS label_observed,

    conversion_value_minor
        - action_cost_minor
        - conversion_cost_minor AS net_value_minor

FROM journey;

-- Validate deduplication
ASSERT (
    SELECT COUNT(*) = 8
    FROM retry_silver
    WHERE is_valid
) AS 'Unexpected number of unique events';

ASSERT (
    SELECT COUNTIF(
        event_type = 'prediction'
        AND delivery_count >= 2
    ) = 1
    FROM retry_silver
) AS 'Prediction deduplication failed';

ASSERT (
    SELECT COUNTIF(
        event_type = 'outcome'
        AND revision = 1
        AND delivery_count >= 2
    ) = 1
    FROM retry_silver
) AS 'Outcome deduplication failed';

-- Confirm older revision really arrived later
ASSERT (
    SELECT
        MAX(IF(revision = 1, publish_time, NULL))
        >
        MAX(IF(revision = 2, publish_time, NULL))
    FROM retry_silver
    WHERE event_type = 'outcome'
) AS 'Out-of-order fixture invalid';

-- Validate latest outcome revision
ASSERT (
    SELECT COUNT(*) = 1
        AND COUNTIF(
            outcome_revision = 2
            AND outcome_status = 'confirmed'
            AND y = 1
            AND label_observed
        ) = 1
    FROM retry_journey
) AS 'Revision ordering failed';

-- Validate recovery from durable outcome
ASSERT (
    SELECT COUNT(*) = 1
        AND COUNTIF(
            prediction_origin = 'decision_snapshot'
            AND decision_origin = 'outcome_snapshot'
            AND context_origin = 'decision_snapshot'
            AND outcome_revision = 2
            AND y = 1
            AND label_observed
            AND ARRAY_LENGTH(JSON_KEYS(business_context, 1)) = 18
            AND ARRAY_LENGTH(JSON_KEYS(ml_features, 1)) = 15
            AND ARRAY_LENGTH(model_input_columns) = 7
        ) = 1
    FROM fallback_journey
) AS 'Snapshot recovery failed';

-- Validate recovered values match original values
ASSERT (
    SELECT COUNTIF(
        a.prediction_id = b.prediction_id
        AND a.cvr = b.cvr
        AND a.model_version = b.model_version
        AND a.artifact_sha256 = b.artifact_sha256
        AND a.net_value_minor = b.net_value_minor
        AND a.net_value_minor = 9300
    ) = 1
    FROM retry_journey a
    CROSS JOIN fallback_journey b
) AS 'Recovered prediction or financial data mismatch';

SELECT
    'duplicates_and_late_delivery' AS scenario,
    prediction_origin,
    context_origin,
    outcome_revision,
    y,
    net_value_minor,
    'PASS' AS test_result
FROM retry_journey

UNION ALL

SELECT
    'snapshot_recovery',
    prediction_origin,
    context_origin,
    outcome_revision,
    y,
    net_value_minor,
    'PASS'
FROM fallback_journey;
