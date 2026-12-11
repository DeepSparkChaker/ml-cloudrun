"""One durable business case per search, with embedded event recovery."""

import json

from google.cloud import firestore

from ml_cloudrun_demo.business_snapshots import (
    DecisionSnapshot,
    OutcomeSnapshot,
)


class BusinessConflict(ValueError):
    """Conflicting retry or lifecycle transition."""


def encode(event):

    payload = json.dumps(
        event.model_dump(mode="json", by_alias=True),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    # Bound document growth:
    # decision + pending outcome + final outcome.

    if len(payload.encode("utf-8")) > 200_000:

        raise BusinessConflict(
            "Business event too large"
        )

    return payload


class BusinessStore:

    def __init__(self, db):

        self.db = db

        self.cases = db.collection(
            "business_cases"
        )

    # ========================================================
    # 1. Commit business decision
    # ========================================================

    def commit_decision(
        self,
        *,
        owner_key,
        search,
        prediction,
        decision,
    ):

        """Create a decision once. Identical retries return False."""

        if not owner_key:

            raise PermissionError("Owner required")

        event = DecisionSnapshot(
            **decision.model_dump(
                exclude={"schema_version"}
            ),
            search=search,
            prediction=prediction,
        )

        payload = encode(event)

        ref = self.cases.document(
            str(event.search_id)
        )

        @firestore.transactional
        def commit(tx):

            old = ref.get(transaction=tx)

            if old.exists:

                data = old.to_dict()

                if data["owner_key"] != owner_key:

                    raise PermissionError(
                        "Case not accessible"
                    )

                if data["decision"] == payload:

                    return False

                raise BusinessConflict(
                    "Search already has a decision"
                )

            tx.create(
                ref,
                {
                    "owner_key": owner_key,
                    "decision": payload,
                    "outcomes": [],
                    "pending_ids": [
                        str(event.event_id)
                    ],
                    "has_pending": True,
                    "created_at": firestore.SERVER_TIMESTAMP,
                },
            )

            return True

        return commit(
            self.db.transaction()
        )

    # ========================================================
    # 2. Record business outcome
    # ========================================================

    def record_outcome(
        self,
        *,
        owner_key,
        outcome,
    ):

        """Append initial pending/final or final revision."""

        if not owner_key:

            raise PermissionError("Owner required")

        ref = self.cases.document(
            str(outcome.search_id)
        )

        @firestore.transactional
        def commit(tx):

            doc = ref.get(transaction=tx)

            if not doc.exists:

                raise BusinessConflict(
                    "Business case not found"
                )

            data = doc.to_dict()

            if data["owner_key"] != owner_key:

                raise PermissionError(
                    "Case not accessible"
                )

            # Recover the trusted prediction and context
            # from our own business database.

            decision = DecisionSnapshot.model_validate_json(
                data["decision"]
            )

            event = OutcomeSnapshot(
                **outcome.model_dump(
                    exclude={"schema_version"}
                ),
                decision=decision,
                prediction_id=decision.prediction_id,
            )

            payload = encode(event)

            history = data["outcomes"]

            # Idempotent event retries.

            if event.revision <= len(history):

                if (
                    history[event.revision - 1]
                    == payload
                ):
                    return False

                raise BusinessConflict(
                    "Outcome revision already committed"
                )

            if event.revision != len(history) + 1:

                raise BusinessConflict(
                    "Invalid outcome revision"
                )

            # Validate lifecycle transition.

            if history:

                previous = OutcomeSnapshot.model_validate_json(
                    history[-1]
                )

                if (
                    previous.status != "pending"
                    or event.status == "pending"
                    or event.outcome_id != previous.outcome_id
                    or event.occurred_at < previous.occurred_at
                ):
                    raise BusinessConflict(
                        "Invalid outcome transition"
                    )

            existing_ids = [
                str(decision.event_id)
            ] + [
                json.loads(item)["event_id"]
                for item in history
            ]

            if str(event.event_id) in existing_ids:

                raise BusinessConflict(
                    "Event identifier already used"
                )

            # Atomically persist the outcome and publication state.

            tx.update(
                ref,
                {
                    "outcomes": history + [payload],
                    "pending_ids": (
                        data["pending_ids"]
                        + [str(event.event_id)]
                    ),
                    "has_pending": True,
                },
            )

            return True

        return commit(
            self.db.transaction()
        )

    # ========================================================
    # 3. Retrieve unpublished events
    # ========================================================

    def pending_events(self, search_id):

        """Internal operation, not a public user endpoint."""

        snapshot = self.cases.document(
            str(search_id)
        ).get()

        if not snapshot.exists:

            return []

        data = snapshot.to_dict()

        pending = set(data["pending_ids"])

        return [
            (
                json.loads(payload)["event_id"],
                payload.encode("utf-8"),
            )
            for payload in [
                data["decision"],
                *data["outcomes"],
            ]
            if json.loads(payload)["event_id"] in pending
        ]

    # ========================================================
    # 4. Confirm publication
    # ========================================================

    def mark_published(
        self,
        search_id,
        event_id,
    ):

        """Call only after Pub/Sub confirms acceptance."""

        ref = self.cases.document(
            str(search_id)
        )

        @firestore.transactional
        def commit(tx):

            doc = ref.get(transaction=tx)

            if not doc.exists:

                raise BusinessConflict(
                    "Business case not found"
                )

            pending = doc.to_dict()["pending_ids"]

            if str(event_id) not in pending:

                return False

            remaining = [
                item
                for item in pending
                if item != str(event_id)
            ]

            tx.update(
                ref,
                {
                    "pending_ids": remaining,
                    "has_pending": bool(remaining),
                },
            )

            return True

        return commit(
            self.db.transaction()
        )

    # ========================================================
    # 5. Reliable business event publication
    # ========================================================

    def publish_case(
        self,
        search_id,
        publish,
        *,
        timeout=5.0,
    ):

        """
        publish(bytes) must return the actual Pub/Sub future.
        """

        count = 0

        for event_id, payload in self.pending_events(search_id):

            future = publish(payload)

            # Wait for broker acknowledgment.
            # On failure, the event remains pending.

            future.result(timeout=timeout)

            self.mark_published(
                search_id,
                event_id,
            )

            count += 1

        return count