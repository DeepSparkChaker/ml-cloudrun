"""Best-effort, non-blocking publisher for prediction and business events."""

from threading import Condition
from time import perf_counter

from google.cloud import pubsub_v1

from ml_cloudrun_demo.events import PredictionEvent
from ml_cloudrun_demo.business_events import BusinessEvent
from ml_cloudrun_demo.telemetry import elapsed_ms, log_event


class EventPublisher:

    def __init__(self, project: str, topic: str):

        flow = pubsub_v1.types.PublishFlowControl(
            message_limit=100,
            byte_limit=1024 * 1024,
            limit_exceeded_behavior=(
                pubsub_v1.types.LimitExceededBehavior.ERROR
            ),
        )

        self._client = pubsub_v1.PublisherClient(
            batch_settings=pubsub_v1.types.BatchSettings(
                max_latency=0.01,
            ),
            publisher_options=pubsub_v1.types.PublisherOptions(
                flow_control=flow,
            ),
        )

        self._topic = self._client.topic_path(project, topic)

        self._condition = Condition()
        self._pending = set()
        self._closed = False

    def publish(
        self,
        event: PredictionEvent | BusinessEvent,
    ) -> bool:
        """Submit an event and detect immediate failures without waiting."""

        fields = {
            "event_type": event.event_type,
            "schema_version": event.schema_version,
            "topic": self._topic,
        }

        for name in (
            "event_id",
            "prediction_id",
            "search_id",
            "impression_id",
            "model_version",
            "source",
            "channel",
            "observation_kind",
        ):
            value = getattr(event, name, None)

            if value is not None:
                fields[name] = str(value)

        if "event_id" not in fields:
            if "prediction_id" in fields:
                fields["event_id"] = fields["prediction_id"]

        start = perf_counter()

        try:
            payload = event.to_bytes()

            with self._condition:

                if self._closed:
                    raise RuntimeError("Publisher closed")

                future = self._client.publish(
                    self._topic,
                    payload,
                )

                self._pending.add(future)
                pending = len(self._pending)

        except Exception as exc:

            log_event(
                "publish_submit_failed",
                severity="WARNING",
                error_type=type(exc).__name__,
                enqueue_ms=elapsed_ms(start),
                **fields,
            )

            return False

        log_event(
            "publish_submitted",
            enqueue_ms=elapsed_ms(start),
            payload_bytes=len(payload),
            pending=pending,
            **fields,
        )

        def on_done(completed):

            try:
                message_id = completed.result()

                log_event(
                    "publish_ack",
                    message_id=message_id,
                    publish_ms=elapsed_ms(start),
                    **fields,
                )

            except Exception as exc:

                log_event(
                    "publish_failed",
                    severity="WARNING",
                    error_type=type(exc).__name__,
                    publish_ms=elapsed_ms(start),
                    **fields,
                )

            finally:
                with self._condition:
                    self._pending.discard(completed)
                    self._condition.notify_all()

        future.add_done_callback(on_done)

        # Detect an already-known failure without waiting.
        if future.done():
            return (
                not future.cancelled()
                and future.exception() is None
            )

        return True

    def close(self, timeout: float = 5.0) -> None:
        """Attempt to flush events during graceful shutdown."""

        with self._condition:

            if self._closed:
                return

            self._closed = True

        try:
            self._client.stop()

        except Exception as exc:

            log_event(
                "publish_shutdown_failed",
                severity="WARNING",
                error_type=type(exc).__name__,
            )

        with self._condition:

            drained = self._condition.wait_for(
                lambda: not self._pending,
                timeout=timeout,
            )

            pending = len(self._pending)

        if not drained:

            log_event(
                "publish_shutdown_unconfirmed",
                severity="WARNING",
                pending=pending,
            )


# Backward compatibility with the deployed inference API.
PredictionPublisher = EventPublisher