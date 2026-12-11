"""Bounded recovery job. Run via Cloud Run Jobs and Cloud Scheduler."""

import os
from time import monotonic

from google.cloud import firestore, pubsub_v1

from ml_cloudrun_demo.business_store import BusinessStore
from ml_cloudrun_demo.telemetry import log_event


def recover(store, publisher, topic, *, budget=60.0):
    failures = 0
    published = 0
    deadline = monotonic() + budget
    query = store.cases.where(
        filter=firestore.FieldFilter("has_pending", "==", True)
    ).order_by("__name__")
    cursor = None

    for _ in range(10):
        page = query.limit(100)
        if cursor is not None:
            page = page.start_after(cursor)
        docs = list(page.stream())
        if not docs:
            break

        for doc in docs:
            if monotonic() >= deadline:
                return published, failures
            try:
                published += store.publish_case(
                    doc.id,
                    lambda payload: publisher.publish(topic, payload),
                    timeout=5.0,
                )
            except Exception as exc:
                failures += 1
                log_event("business_publish_failed", severity="ERROR",
                          search_id=doc.id, error_type=type(exc).__name__)

        cursor = docs[-1]

    return published, failures


def main():
    project = os.environ["GCP_PROJECT_ID"]
    db = firestore.Client(project=project)
    publisher = pubsub_v1.PublisherClient()
    topic = publisher.topic_path(project, os.environ["BUSINESS_TOPIC"])
    store = BusinessStore(db)

    try:
        published, failures = recover(store, publisher, topic)
        log_event("business_recovery_completed",
                  published=published, failures=failures)
    finally:
        publisher.stop()
        db.close()

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
