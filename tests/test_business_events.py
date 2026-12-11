"""Local contract tests for ml_cloudrun_demo.business_events.

Run from the project root:
    uv run --group api python tests/test_business_events.py

Uses unittest (standard library) and your existing Pydantic contracts.
No model inference, network calls or GCP resources are required.
"""

import unittest
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from pydantic import ValidationError

from ml_cloudrun_demo.data_contract import Customer, FEATURES
from ml_cloudrun_demo.events import PredictionEvent
from ml_cloudrun_demo.business_events import (
    SearchEvent,
    PredictionEventV2,
    DecisionEvent,
    OutcomeEvent,
    Financials,
)


class TestBusinessEvents(unittest.TestCase):
    def setUp(self):
        self.link = {
            "search_id": uuid4(),
            "customer_id": uuid4(),
            "observation_kind": "simulation",
        }
        self.customer = Customer.model_validate({
            "age": 45,
            "job": "management",
            "marital": "married",
            "education": "university.degree",
            "default": "no",
            "housing": "yes",
            "loan": "no",
            "previous": 2,
            "pdays": 6,
            "poutcome": "success",
            "emp.var.rate": -1.8,
            "cons.price.idx": 92.893,
            "cons.conf.idx": -46.2,
            "euribor3m": 1.299,
            "nr.employed": 5099.1,
        })
        self.base = dict(
            features=self.customer,
            model_version="baseline-v1",
            artifact_sha256="a" * 64,
            cvr=0.82,
            inference_ms=6.4,
        )
        self.columns = tuple(FEATURES)

    def prediction(self, **overrides):
        return PredictionEventV2(**{
            **self.base, **self.link,
            "model_input_columns": self.columns, **overrides,
        })

    def search(self, **overrides):
        return SearchEvent(**{
            **self.link,
            "context_version": "bank-context-v1",
            "context": {
                **self.customer.model_dump(by_alias=True),
                "tenure_months": 36,
                "campaign_channel": "phone",
            },
            **overrides,
        })

    def decision(self, **overrides):
        return DecisionEvent(**{
            **self.link,
            "prediction_id": uuid4(),
            "policy_version": "contact-v1",
            "action": "call_customer",
            "exposed": True,
            **overrides,
        })

    def outcome(self, **overrides):
        return OutcomeEvent(**{
            **self.link,
            "decision_id": uuid4(),
            "status": "confirmed",
            "y": 1,
            **overrides,
        })

    def test_complete_event_chain(self):
        search = self.search()
        prediction = self.prediction()
        decision = self.decision(prediction_id=prediction.prediction_id)
        financials = Financials(
            currency="EUR", conversion_value_minor=10000,
            action_cost_minor=200, conversion_cost_minor=500,
        )
        outcome = self.outcome(
            decision_id=decision.decision_id, financials=financials,
            business_reference="simulation-subscription-001",
        )

        for event in (search, prediction, decision, outcome):
            self.assertEqual(event.search_id, self.link["search_id"])
            self.assertEqual(event.customer_id, self.link["customer_id"])
            self.assertEqual(event.observation_kind, "simulation")
            self.assertEqual(
                type(event).model_validate_json(event.to_bytes()), event
            )

        self.assertEqual(decision.prediction_id, prediction.prediction_id)
        self.assertEqual(outcome.decision_id, decision.decision_id)
        self.assertEqual(outcome.y, 1)
        self.assertEqual(outcome.financials.net_value_minor, 9300)
        self.assertEqual(prediction.schema_version, 2)

    def test_context_and_model_features_are_separate(self):
        search = self.search()
        prediction = self.prediction()
        self.assertEqual(len(prediction.model_input_columns), 15)
        self.assertEqual(len(search.context), 17)
        self.assertIn("tenure_months", search.context)
        self.assertNotIn("tenure_months", prediction.features.model_dump(by_alias=True))
        self.assertEqual(prediction.model_input_columns, self.columns)

    def test_legacy_prediction_v1(self):
        event = PredictionEvent(**self.base)
        self.assertEqual(event.schema_version, 1)
        self.assertEqual(PredictionEvent.model_validate_json(event.to_bytes()), event)

    def test_standalone_prediction_v2(self):
        event = PredictionEventV2(**self.base, model_input_columns=self.columns)
        self.assertIsNone(event.search_id)
        self.assertIsNone(event.customer_id)
        self.assertIsNone(event.observation_kind)

    def test_partial_business_link_rejected(self):
        for field in self.link:
            with self.subTest(field=field), self.assertRaises(ValidationError):
                self.prediction(**{field: None})

    def test_replay_prediction_and_forbidden_link(self):
        replay = dict(source="replay", sample_id=uuid4(), replay_run_id=uuid4())
        event = PredictionEventV2(
            **self.base, **replay, model_input_columns=self.columns,
        )
        self.assertEqual(event.source, "replay")
        self.assertIsNone(event.search_id)
        self.assertEqual(PredictionEventV2.model_validate_json(event.to_bytes()), event)
        with self.assertRaises(ValidationError):
            self.prediction(**replay)
        with self.assertRaises(ValidationError):
            PredictionEventV2(
                **self.base, model_input_columns=self.columns, source="replay",
            )

    def test_invalid_model_columns(self):
        for columns in ((), ("unknown_column",), (self.columns[0],) * 2):
            with self.subTest(columns=columns), self.assertRaises(ValidationError):
                self.prediction(model_input_columns=columns)

    def test_invalid_cvr(self):
        for value in (-0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                self.prediction(cvr=value)

    def test_nonfinite_context_and_details(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    self.search(context={"nested": [value]})
                with self.assertRaises(ValidationError):
                    self.decision(details={"nested": [value]})

    def test_invalid_business_event_fields(self):
        with self.assertRaises(ValidationError):
            self.search(context={})
        with self.assertRaises(ValidationError):
            self.search(context_version="")
        with self.assertRaises(ValidationError):
            self.search(extra_field="unexpected")
        with self.assertRaises(ValidationError):
            self.search(occurred_at=datetime(2026, 1, 1))

    def test_decision_exposure_rules(self):
        self.decision(action="no_contact", exposed=False)
        self.decision(action="call_customer", exposed=False)
        self.decision(action="display_offer", exposed=True)
        for action, exposed in (("no_contact", True), ("display_offer", False)):
            with self.subTest(action=action), self.assertRaises(ValidationError):
                self.decision(action=action, exposed=exposed)

    def test_decision_expiration(self):
        now = datetime.now(timezone.utc)
        self.decision(occurred_at=now, expires_at=now + timedelta(hours=1))
        with self.assertRaises(ValidationError):
            self.decision(occurred_at=now, expires_at=now - timedelta(seconds=1))

    def test_outcome_status_label_combinations(self):
        expected = {
            "pending": None, "confirmed": 1, "declined": 0,
            "expired": 0, "not_exposed": None,
        }
        for status, correct in expected.items():
            with self.subTest(status=status):
                self.assertEqual(self.outcome(status=status, y=correct).y, correct)
                for incorrect in (None, 0, 1):
                    if incorrect != correct:
                        with self.assertRaises(ValidationError):
                            self.outcome(status=status, y=incorrect)

    def test_outcome_revision(self):
        first = self.outcome(status="pending", y=None, revision=1)
        later = self.outcome(
            outcome_id=first.outcome_id, decision_id=first.decision_id,
            revision=2, status="confirmed", y=1,
        )
        self.assertEqual(later.revision, 2)
        self.assertNotEqual(first.event_id, later.event_id)
        # The contract validates individual records, not database-level ordering.
        with self.assertRaises(ValidationError):
            self.outcome(revision=0)

    def test_financial_calculations(self):
        scenarios = [(10000, 200, 500, 9300), (0, 200, 0, -200),
                     (None, 200, 0, None), (10000, None, 500, None),
                     (10000, 200, None, None)]
        for value, action, cost, expected in scenarios:
            with self.subTest(value=value, action=action, cost=cost):
                event = Financials(
                    currency="EUR", conversion_value_minor=value,
                    action_cost_minor=action, conversion_cost_minor=cost,
                )
                self.assertEqual(event.net_value_minor, expected)
        with self.assertRaises(ValidationError):
            Financials(currency="eur")
        with self.assertRaises(ValidationError):
            Financials(currency="EUR", action_cost_minor=-1)
        with self.assertRaises(ValidationError):
            Financials(currency="EUR", action_cost_minor=1.5)

    def test_retry_preserves_event_identity(self):
        event = self.search()
        first_payload = event.to_bytes()
        restored = SearchEvent.model_validate_json(first_payload)
        self.assertEqual(restored.event_id, event.event_id)
        self.assertEqual(restored.to_bytes(), first_payload)


if __name__ == "__main__":
    unittest.main(verbosity=2)
