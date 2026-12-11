"""Integration tests with mocked cloud services and real business-store logic."""
import os
import httpx
from unittest import TestCase, main
from unittest.mock import Mock, patch
from uuid import uuid4

from fastapi.testclient import TestClient
from ml_cloudrun_demo import business_api as api
from ml_cloudrun_demo.auth import Identity
from ml_cloudrun_demo.business_events import ClickEvent, ImpressionEvent, PredictionEventV2, SearchEvent
from test_business_store import FakeDB, atomic

PAYLOAD = {
    "age": 45, "job": "management", "marital": "married",
    "education": "university.degree", "default": "no",
    "housing": "yes", "loan": "no", "previous": 2,
    "pdays": 6, "poutcome": "success", "emp.var.rate": -1.8,
    "cons.price.idx": 92.893, "cons.conf.idx": -46.2,
    "euribor3m": 1.299, "nr.employed": 5099.1,
}


def reply(customer, *, search_id, customer_id, channel, explain):
    event = PredictionEventV2(
        features=customer, model_input_columns=("age","job"),
        model_version="baseline-v1", artifact_sha256="a"*64,
        cvr=.82, inference_ms=7.5, search_id=search_id,
        customer_id=customer_id, channel=channel, observation_kind="simulation",
    )
    return {**event.model_dump(mode="json", by_alias=True),
            "prediction_event": event.model_dump(mode="json", by_alias=True),
            "prediction_id": str(event.prediction_id)}


class TestBusinessIntegration(TestCase):
    def setUp(self):
        stack=self.enterContext
        self.db=FakeDB()
        self.db.close=Mock()
        self.identity=Identity(str(uuid4()), guest=True)
        self.ml=Mock()
        self.ml.predict.side_effect=reply
        self.publisher=Mock()
        self.publisher.publish.return_value=True
        stack(patch.object(api, "EventPublisher", return_value=self.publisher))
        stack(patch.object(api, "init_auth"))
        stack(patch.object(api.firestore, "Client", return_value=self.db))
        stack(patch.object(api.firestore, "transactional", atomic))
        stack(patch.object(api, "MLClient", return_value=self.ml))
        stack(patch.dict(os.environ, {"FIREBASE_PROJECT_ID":"test",
            "ML_URL":"https://test.run.app", "RECEIPT_SECRET":"a"*64,
            "GCP_PROJECT_ID":"test", "BUSINESS_TOPIC":"business-events"}))
        api.app.dependency_overrides[api.get_identity]=lambda:self.identity
        self.addCleanup(api.app.dependency_overrides.clear)
        self.client=stack(TestClient(api.app))

    def predict(self):
        r=self.client.post("/api/v1/predict",json=PAYLOAD)
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(self.db.docs,{})
        return r.json()

    def decision(self,p,action="call_customer"):
        return self.client.post("/api/v1/decisions",json={"receipt":p["receipt"],"action":action})

    def test_search_context_and_order(self):
        sequence=[]
        def infer(*args, **kwargs):
            sequence.append("inference")
            self.publisher.publish.assert_not_called()
            return reply(*args, **kwargs)
        def publish(event):
            sequence.append("publish")
            return True
        self.ml.predict.side_effect=infer
        self.publisher.publish.side_effect=publish
        p=self.predict()
        search=self.publisher.publish.call_args.args[0]
        self.assertIsInstance(search, SearchEvent)
        self.assertEqual(sequence, ["inference", "publish"])
        self.publisher.publish.assert_called_once()
        self.assertEqual(str(search.search_id), p["search_id"])
        self.assertEqual(str(search.customer_id), p["customer_id"])
        self.assertEqual(search.context, PAYLOAD)
        self.assertNotIn("recommendation", p)
        receipt=api.app.state.receipts.verify(p["receipt"], api.owner_key(self.identity))
        self.assertEqual(receipt.search, search)
        self.assertEqual(str(receipt.prediction.prediction_id), p["prediction_id"])

    def test_extended_context_and_snapshot(self):
        extra = {"tenure_months": 24, "customer_segment": "retail",
                 "campaign_channel": "email"}
        result = self.client.post("/api/v1/predict", json={**PAYLOAD, **extra})
        self.assertEqual(result.status_code, 200, result.text)
        p = result.json()
        sent = self.ml.predict.call_args.args[0]
        self.assertEqual(sent.model_dump(by_alias=True), PAYLOAD)
        search = self.publisher.publish.call_args.args[0]
        self.assertEqual(search.context, {**PAYLOAD, **extra})
        self.assertEqual(search.context_version, "bank-demo-v2")
        self.assertEqual(p["prediction_event"]["features"], PAYLOAD)
        receipt = api.app.state.receipts.verify(p["receipt"], api.owner_key(self.identity))
        self.assertEqual(receipt.search.context, search.context)
        self.assertEqual(self.decision(p).status_code, 200)
        data = next(iter(self.db.docs.values()))
        from ml_cloudrun_demo.business_snapshots import DecisionSnapshot
        snapshot = DecisionSnapshot.model_validate_json(data["decision"])
        self.assertEqual(snapshot.search.context, search.context)
        self.assertEqual(snapshot.prediction.features.model_dump(by_alias=True), PAYLOAD)

    def test_unapproved_context_rejected(self):
        for extra in ({"unapproved_field": "x"}, {"tenure_months": -1}):
            r = self.client.post("/api/v1/predict", json={**PAYLOAD, **extra})
            self.assertEqual(r.status_code, 422, r.text)
        self.ml.predict.assert_not_called()
        self.publisher.publish.assert_not_called()

    def test_click_recommendation_and_impressions(self):
        with patch.object(api, "recommend_contact", wraps=api.recommend_contact) as policy:
            p = self.predict()
            policy.assert_not_called()
            self.assertNotIn("recommendation", p)
            self.publisher.publish.assert_called_once()
            impression_id = str(uuid4())
            body = {"receipt": p["receipt"], "impression_id": impression_id}
            with patch.object(api.app.state.access, "reserve", side_effect=AssertionError):
                r = self.client.post("/api/v1/impressions", json={**body, "target":"prediction_result"})
                self.assertEqual(r.status_code, 200, r.text)
                impression = self.publisher.publish.call_args.args[0]
                self.assertIsInstance(impression, ImpressionEvent)
                self.assertEqual(str(impression.impression_id), impression_id)
                click = {**body, "click_id": str(uuid4())}
                r = self.client.post("/api/v1/recommendations", json=click)
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(r.json()["recommendation"]["band"], "high")
                event = self.publisher.publish.call_args.args[0]
                self.assertIsInstance(event, ClickEvent)
                self.assertEqual(event.impression_id, impression.impression_id)
                self.assertEqual(event.prediction_id, impression.prediction_id)
                self.assertEqual(event.search_id, impression.search_id)
                self.assertEqual(event.action, "request_recommendation")
                self.assertEqual(event.recommendation_policy_version, "bank-contact-v1")
                self.assertEqual(str(event.prediction_id), p["prediction_id"])
                policy.assert_called_once_with(.82)
                retry = self.client.post("/api/v1/recommendations", json=click)
                self.assertEqual(retry.json()["event_id"], r.json()["event_id"])
                shown = self.client.post("/api/v1/impressions", json={
                    "receipt": p["receipt"], "impression_id": str(uuid4()),
                    "target": "recommendation"})
                self.assertEqual(shown.status_code, 200, shown.text)
                self.assertEqual(self.publisher.publish.call_args.args[0].target, "recommendation")
            self.ml.predict.assert_called_once()
            self.assertEqual(self.db.docs, {})

    def test_interaction_receipt_protection(self):
        p = self.predict()
        body = {"receipt": p["receipt"], "impression_id": str(uuid4()), "click_id": str(uuid4())}
        bad = body["receipt"][:-1] + ("a" if body["receipt"][-1] != "a" else "b")
        r = self.client.post("/api/v1/recommendations", json={**body, "receipt":bad})
        self.assertEqual(r.status_code, 400)
        self.identity = Identity(str(uuid4()), guest=True)
        self.assertEqual(self.client.post("/api/v1/recommendations", json=body).status_code, 400)
        self.publisher.publish.assert_called_once()

    def test_interaction_publication_failure(self):
        p = self.predict()
        body = {"receipt": p["receipt"], "impression_id": str(uuid4()), "click_id": str(uuid4())}
        self.publisher.publish.side_effect = RuntimeError("unavailable")
        r = self.client.post("/api/v1/recommendations", json=body)
        self.assertEqual(r.status_code, 200)
        self.assertFalse(r.json()["telemetry_submitted"])
        self.assertEqual(r.json()["recommendation"]["band"], "high")
        self.ml.predict.assert_called_once()

    def test_recommendation_boundaries(self):
        for cvr, band in [(0.0,"low"),(0.1499,"low"),(0.15,"moderate"),
                          (0.20,"moderate"),(0.2001,"high"),(1.0,"high")]:
            with self.subTest(cvr=cvr):
                r=api.recommend_contact(cvr)
                self.assertEqual(r.band,band)
                self.assertEqual(r.policy_version,"bank-contact-v1")

    def test_search_rejected_does_not_break_prediction(self):
        self.publisher.publish.return_value=False
        self.predict()
        self.publisher.publish.assert_called_once()

    def test_search_exception_does_not_break_prediction(self):
        self.publisher.publish.side_effect=RuntimeError("test")
        self.predict()
        self.publisher.publish.assert_called_once()

    def test_ml_timeout_still_emits_search(self):
        self.ml.predict.side_effect=httpx.ReadTimeout("test")
        response=self.client.post("/api/v1/predict", json=PAYLOAD)
        self.assertEqual(response.status_code,504)
        self.publisher.publish.assert_called_once()
        self.assertIsInstance(self.publisher.publish.call_args.args[0],SearchEvent)
        self.assertEqual(self.db.docs,{})

    def test_unauthorized_attempt_does_not_emit_search(self):
        with patch.object(api.app.state.access,"reserve",side_effect=api.HTTPException(429,"limit")):
            response=self.client.post("/api/v1/predict",json=PAYLOAD)
        self.assertEqual(response.status_code,429)
        self.ml.predict.assert_not_called()
        self.publisher.publish.assert_not_called()

    def test_complete_chain(self):
        p=self.predict()
        r=self.decision(p)
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(r.json()["prediction_id"],p["prediction_id"])
        self.assertEqual(self.decision(p).json(),r.json())
        self.assertEqual(self.decision(p,"no_contact").status_code,409)
        path=f"/api/v1/cases/{p['search_id']}/outcomes"
        self.assertEqual(self.client.post(path,json={"revision":1,"status":"pending"}).status_code,200)
        r=self.client.post(path,json={"revision":2,"status":"confirmed"})
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(r.json()["y"],1)
        self.assertEqual(self.client.post(path,json={"revision":2,"status":"confirmed"}).status_code,200)
        self.assertEqual(self.client.post(path,json={"revision":2,"status":"declined"}).status_code,409)
        self.assertEqual(len(self.db.docs),1)
        data=next(iter(self.db.docs.values()))
        self.assertEqual(len(data["pending_ids"]),3)

    def test_tampering_and_owner(self):
        p=self.predict()
        original=p["receipt"]
        p["receipt"]=original[:-1]+("a" if original[-1]!="a" else "b")
        self.assertEqual(self.decision(p).status_code,400)
        p["receipt"]=original
        self.assertEqual(self.decision(p).status_code,200)
        self.identity=Identity(str(uuid4()),guest=True)
        self.assertEqual(self.decision(p).status_code,400)
        self.assertEqual(self.client.get(f"/api/v1/cases/{p['search_id']}").status_code,404)

    def test_no_contact(self):
        p=self.predict()
        self.assertEqual(self.decision(p,"no_contact").status_code,200)
        path=f"/api/v1/cases/{p['search_id']}/outcomes"
        self.assertEqual(self.client.post(path,json={"revision":1,"status":"confirmed"}).status_code,422)
        r=self.client.post(path,json={"revision":1,"status":"not_exposed"})
        self.assertEqual(r.status_code,200,r.text)
        self.assertIsNone(r.json()["y"])

if __name__=="__main__":
    main(verbosity=2)
