"""Mocked service integration tests; no GCP or trained artifact required."""

import hashlib
import json
import os

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np

from fastapi.testclient import TestClient

from ml_cloudrun_demo import inference_api as api

from ml_cloudrun_demo.business_events import (
    PredictionEventV2,
)

from ml_cloudrun_demo.data_contract import FEATURES


PAYLOAD = {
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
}


class TestInferenceAPI(TestCase):

    # ========================================================
    # Test initialization
    # ========================================================

    def setUp(self):

        stack = self.enterContext

        path = (
            Path(stack(TemporaryDirectory()))
            / "model.joblib"
        )

        path.write_bytes(b"mock artifact")

        # Mock trained model.
        self.model = Mock()

        self.model.classes_ = np.array([0, 1])

        self.model.feature_names_in_ = np.array(
            FEATURES
        )

        self.model.predict_proba.return_value = (
            np.array([[0.18, 0.82]])
        )

        # Mock Pub/Sub publisher.
        self.publisher = Mock()

        self.publisher.publish.return_value = True

        # Mock SHAP explainer.
        self.explainer = Mock()

        self.explainer.explain.return_value = {
            "base_value": 0.0,
            "reference_cvr": 0.5,
            "raw_cvr": 0.82,
            "unit": "log-odds",
            "shap_values": {"age": 0.1},
            "summary": "mock",
        }

        # Replace real dependencies.
        stack(
            patch.object(
                api,
                "MODEL_PATH",
                path,
            )
        )

        stack(
            patch.object(
                api,
                "MODEL_VERSION",
                "baseline-v1",
            )
        )

        self.load = stack(
            patch.object(
                api.joblib,
                "load",
                return_value=self.model,
            )
        )

        stack(
            patch.object(
                api,
                "Explainer",
                return_value=self.explainer,
            )
        )

        stack(
            patch.object(
                api,
                "PredictionPublisher",
                return_value=self.publisher,
            )
        )

        stack(
            patch.dict(
                os.environ,
                {
                    "GCP_PROJECT_ID": "test",
                    "PUBSUB_TOPIC": "test",
                },
            )
        )

        self.client = stack(
            TestClient(api.app)
        )

    # ========================================================
    # 1. Direct inference
    # ========================================================

    def test_direct_prediction(self):

        result = self.client.post(
            "/api/v1/predict",
            json=PAYLOAD,
        )

        self.assertEqual(
            result.status_code,
            200,
        )

        data = result.json()

        self.assertNotIn("quota", data)

        self.assertNotIn("prediction_event", data)

        event = (
            self.publisher.publish.call_args.args[0]
        )

        self.assertIsInstance(
            event,
            PredictionEventV2,
        )

        self.assertEqual(
            str(event.prediction_id),
            data["prediction_id"],
        )

        self.assertIsNone(event.search_id)

        self.assertEqual(
            event.cvr,
            data["cvr"],
        )

        self.assertEqual(
            event.artifact_sha256,
            hashlib.sha256(
                b"mock artifact"
            ).hexdigest(),
        )

        self.assertEqual(
            tuple(
                self.model.predict_proba.call_args
                .args[0].columns
            ),
            FEATURES,
        )

    # ========================================================
    # 2. Business-linked inference
    # ========================================================

    def test_linked_prediction(self):

        headers = {
            "X-Search-ID": str(uuid4()),
            "X-Customer-ID": str(uuid4()),
            "X-Observation-Kind": "simulation",
            "X-Client-Channel": "ui",
        }

        result = self.client.post(
            "/api/v1/predict?explain=true",
            json=PAYLOAD,
            headers=headers,
        )

        self.assertEqual(
            result.status_code,
            200,
        )

        data = result.json()

        event = (
            self.publisher.publish.call_args.args[0]
        )

        restored = PredictionEventV2.model_validate_json(
            json.dumps(
                data["prediction_event"]
            )
        )

        self.assertEqual(restored, event)

        self.assertEqual(
            str(event.search_id),
            headers["X-Search-ID"],
        )

        self.assertEqual(
            str(event.customer_id),
            headers["X-Customer-ID"],
        )

        self.assertEqual(
            event.channel,
            "ui",
        )

        self.assertEqual(
            event.observation_kind,
            "simulation",
        )

        self.assertEqual(
            data["explanation"]["unit"],
            "log-odds",
        )

        self.explainer.explain.assert_called_once()

    # ========================================================
    # 3. Reject incomplete business headers
    # ========================================================

    def test_partial_headers(self):

        result = self.client.post(
            "/api/v1/predict",
            json=PAYLOAD,
            headers={
                "X-Search-ID": str(uuid4()),
            },
        )

        self.assertEqual(
            result.status_code,
            422,
        )

        self.model.predict_proba.assert_not_called()

        self.publisher.publish.assert_not_called()

    # ========================================================
    # 4. Reject invalid UUID
    # ========================================================

    def test_bad_uuid(self):

        result = self.client.post(
            "/api/v1/predict",
            json=PAYLOAD,
            headers={
                "X-Search-ID": "bad",
            },
        )

        self.assertEqual(
            result.status_code,
            422,
        )

    # ========================================================
    # 5. Reject invalid features
    # ========================================================

    def test_invalid_features(self):

        result = self.client.post(
            "/api/v1/predict",
            json={
                **PAYLOAD,
                "age": -1,
            },
        )

        self.assertEqual(
            result.status_code,
            422,
        )

        self.model.predict_proba.assert_not_called()

    # ========================================================
    # 6. Pub/Sub exception must not block inference
    # ========================================================

    def test_publisher_exception(self):

        self.publisher.publish.side_effect = (
            RuntimeError("unavailable")
        )

        result = self.client.post(
            "/api/v1/predict",
            json=PAYLOAD,
        )

        self.assertEqual(
            result.status_code,
            200,
        )

    # ========================================================
    # 7. Pub/Sub submission failure
    # ========================================================

    def test_publisher_reject(self):

        self.publisher.publish.return_value = False

        result = self.client.post(
            "/api/v1/predict",
            json=PAYLOAD,
        )

        self.assertEqual(
            result.status_code,
            200,
        )

    # ========================================================
    # 8. Model loaded only once
    # ========================================================

    def test_model_loaded_once(self):

        self.assertEqual(
            self.client.get("/health").status_code,
            200,
        )

        for _ in range(2):

            result = self.client.post(
                "/api/v1/predict",
                json=PAYLOAD,
            )

            self.assertEqual(
                result.status_code,
                200,
            )

        self.load.assert_called_once()


if __name__ == "__main__":

    main(verbosity=2)