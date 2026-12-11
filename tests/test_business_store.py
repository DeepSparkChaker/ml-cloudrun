"""Local transactional-store tests. No cloud writes."""
import json
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch
from uuid import uuid4

from ml_cloudrun_demo import business_store as store
from ml_cloudrun_demo.business_events import (
    SearchEvent, PredictionEventV2, DecisionEvent, OutcomeEvent,
)
from ml_cloudrun_demo.data_contract import Customer


class FakeDB:
    def __init__(self):
        self.docs = {}
        self.fail_commit = False

    def collection(self, name):
        return SimpleNamespace(
            document=lambda key: Ref((name, key), self)
        )

    def transaction(self):
        return Tx(self)


class Ref:
    def __init__(self, path, db):
        self.path = path
        self.db = db

    def get(self, *, transaction=None):
        if transaction is not None:
            assert not transaction.writing, "Read after write"
        value = (self.db.docs if transaction is None else transaction.docs).get(self.path)
        return SimpleNamespace(
            exists=value is not None,
            to_dict=lambda: deepcopy(value),
        )


class Tx:
    def __init__(self, db):
        self.db = db
        self.docs = deepcopy(db.docs)
        self.writing = False

    def create(self, ref, data):
        self.writing = True
        assert ref.path not in self.docs
        self.docs[ref.path] = dict(data)

    def update(self, ref, data):
        self.writing = True
        self.docs[ref.path].update(data)


def atomic(function):
    def run(tx):
        result = function(tx)
        if tx.db.fail_commit:
            raise RuntimeError("Simulated commit failure")
        tx.db.docs = tx.docs
        return result
    return run


class TestBusinessStore(TestCase):
    def setUp(self):
        self.enterContext(
            patch.object(store.firestore, "transactional", atomic)
        )
        self.db = FakeDB()
        self.store = store.BusinessStore(self.db)
        t = datetime.now(timezone.utc)
        link = dict(
            search_id=uuid4(), customer_id=uuid4(),
            observation_kind="simulation",
        )
        features = Customer.model_validate({
            "age": 45, "job": "management", "marital": "married",
            "education": "university.degree", "default": "no",
            "housing": "yes", "loan": "no", "previous": 2,
            "pdays": 6, "poutcome": "success", "emp.var.rate": -1.8,
            "cons.price.idx": 92.893, "cons.conf.idx": -46.2,
            "euribor3m": 1.299, "nr.employed": 5099.1,
        })
        self.search = SearchEvent(
            **link, occurred_at=t,
            context_version="bank-demo-v1",
            context=features.model_dump(mode="json", by_alias=True),
        )
        self.prediction = PredictionEventV2(
            **link, predicted_at=t, features=features,
            model_input_columns=("age", "job"),
            model_version="baseline-v1",
            artifact_sha256="a"*64, cvr=.82, inference_ms=7.5,
        )
        self.decision = DecisionEvent(
            **link, occurred_at=t, prediction_id=self.prediction.prediction_id,
            action="call_customer", exposed=True, policy_version="demo-v1",
            expires_at=t+timedelta(days=7),
        )
        self.pending = OutcomeEvent(
            **link, occurred_at=t, decision_id=self.decision.decision_id,
            status="pending", y=None,
        )

    def commit(self, **kw):
        args = dict(owner_key="user:one", search=self.search,
                    prediction=self.prediction, decision=self.decision)
        return self.store.commit_decision(**(args | kw))

    def outcome(self, event, owner="user:one"):
        return self.store.record_outcome(owner_key=owner, outcome=event)

    def test_decision_atomic_and_idempotent(self):
        self.assertTrue(self.commit())
        self.assertFalse(self.commit())
        self.assertEqual(len(self.db.docs), 1)
        recovered = json.loads(self.store.pending_events(self.search.search_id)[0][1])
        self.assertEqual(recovered["prediction"],
                         self.prediction.model_dump(mode="json", by_alias=True))

    def test_conflicting_decision(self):
        self.commit()
        other = self.decision.model_copy(update={"decision_id": uuid4()})
        with self.assertRaises(store.BusinessConflict):
            self.commit(decision=other)

    def test_mismatched_prediction(self):
        other = self.decision.model_copy(update={"prediction_id": uuid4()})
        with self.assertRaises(ValueError):
            self.commit(decision=other)
        self.assertEqual(self.db.docs, {})

    def test_outcome_revisions(self):
        self.commit()
        self.assertTrue(self.outcome(self.pending))
        confirmed = self.pending.model_copy(update={
            "event_id": uuid4(), "revision": 2, "status": "confirmed", "y": 1,
        })
        self.assertTrue(self.outcome(confirmed))
        self.assertFalse(self.outcome(self.pending))
        self.assertFalse(self.outcome(confirmed))
        self.assertEqual(len(self.db.docs), 1)
        self.assertEqual(len(self.store.pending_events(self.search.search_id)), 3)
        with self.assertRaises(store.BusinessConflict):
            self.outcome(confirmed.model_copy(update={"revision": 3}))

    def test_wrong_owner(self):
        self.commit()
        with self.assertRaises(PermissionError):
            self.outcome(self.pending, owner="user:two")

    def test_early_expiry(self):
        self.commit()
        expired = self.pending.model_copy(update={"status": "expired", "y": 0})
        with self.assertRaises(ValueError):
            self.outcome(expired)

    def test_not_contacted(self):
        self.commit(decision=self.decision.model_copy(update={
            "action": "no_contact", "exposed": False,
        }))
        with self.assertRaises(ValueError):
            self.outcome(self.pending)
        self.assertTrue(self.outcome(self.pending.model_copy(
            update={"status": "not_exposed"},
        )))

    def test_outcome_has_full_prediction_and_context(self):
        self.commit()
        self.outcome(self.pending)
        payload = json.loads(self.store.pending_events(self.search.search_id)[-1][1])
        self.assertEqual(payload["prediction_id"], str(self.prediction.prediction_id))
        self.assertEqual(payload["decision"]["prediction"],
                         self.prediction.model_dump(mode="json", by_alias=True))
        self.assertEqual(payload["decision"]["search"]["context"], self.search.context)

    def test_publish_ack_and_retry(self):
        self.commit()
        self.outcome(self.pending)
        publish = Mock()
        publish.return_value.result.side_effect = TimeoutError("no ACK")
        with self.assertRaises(TimeoutError):
            self.store.publish_case(self.search.search_id, publish)
        self.assertEqual(len(self.store.pending_events(self.search.search_id)), 2)
        publish.return_value.result.side_effect = None
        publish.return_value.result.return_value = "msg"
        self.assertEqual(self.store.publish_case(self.search.search_id, publish), 2)
        self.assertEqual(self.store.pending_events(self.search.search_id), [])
        self.assertFalse(self.commit())
        self.assertFalse(self.outcome(self.pending))

    def test_rollback(self):
        self.db.fail_commit = True
        with self.assertRaises(RuntimeError):
            self.commit()
        self.assertEqual(self.db.docs, {})


if __name__ == "__main__":
    main(verbosity=2)
