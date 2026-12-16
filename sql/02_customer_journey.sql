
CREATE OR REPLACE TABLE FUNCTION
`crispdmops-uvt-2026.ml_monitoring.customer_journey_v1`(
    window_start TIMESTAMP,
    window_end TIMESTAMP
)
AS (

WITH events AS (

    SELECT *
    FROM `crispdmops-uvt-2026.ml_monitoring.silver_events_v1`(
        window_start,
        window_end
    )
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

FROM journey

);

