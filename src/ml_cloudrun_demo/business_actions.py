"""Authenticated, simulation-only business actions and signed prediction receipts."""

import base64
import hashlib
import hmac
from datetime import datetime, timedelta, timezone
from time import time
from typing import Annotated, Literal
from uuid import UUID, uuid5

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ml_cloudrun_demo.access_limits import firestore_role_lookup
from ml_cloudrun_demo.auth import Identity, get_identity
from ml_cloudrun_demo.business_events import (
    DecisionEvent, Financials, OutcomeEvent, PredictionEventV2, SearchEvent,
)
from ml_cloudrun_demo.business_snapshots import DecisionSnapshot, OutcomeSnapshot
from ml_cloudrun_demo.business_store import BusinessConflict
from ml_cloudrun_demo.telemetry import log_event


def now():
    return datetime.now(timezone.utc)


def owner_key(identity):
    return ("guest:" if identity.guest else "user:") + identity.uid


class Receipt(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    purpose: Literal["bank-decision-v1"] = "bank-decision-v1"
    owner: str
    expires: int
    search: SearchEvent
    prediction: PredictionEventV2


class ReceiptCodec:
    def __init__(self, secret: str, ttl=1800):
        self.key = secret.encode("utf-8")
        if len(self.key) < 32 or ttl <= 0:
            raise ValueError("Invalid receipt configuration")
        self.ttl = ttl

    def issue(self, owner, search, prediction):
        record = Receipt(
            owner=owner, expires=int(time()) + self.ttl,
            search=search, prediction=prediction,
        )
        payload = base64.urlsafe_b64encode(
            record.model_dump_json(by_alias=True).encode("utf-8")
        )
        signature = hmac.new(self.key, payload, hashlib.sha256).hexdigest()
        return payload.decode("ascii") + "." + signature

    def verify(self, token, owner):
        try:
            if len(token) > 32768:
                raise ValueError("Receipt too large")
            encoded, signature = token.split(".", 1)
            payload = encoded.encode("ascii")
            expected = hmac.new(self.key, payload, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(signature.encode("ascii"), expected.encode("ascii")):
                raise ValueError("Invalid signature")
            record = Receipt.model_validate_json(
                base64.b64decode(payload, altchars=b"-_", validate=True)
            )
            if record.owner != owner or record.expires <= int(time()):
                raise ValueError("Invalid owner or expiration")
            if record.search.observation_kind != "simulation":
                raise ValueError("Only simulations supported")
            return record
        except (ValueError, UnicodeError) as exc:
            raise HTTPException(400, "Invalid or expired prediction receipt") from exc


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    receipt: str = Field(min_length=1, max_length=32768)
    action: Literal["call_customer", "no_contact"]


class OutcomeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: Literal[1, 2]
    status: Literal["pending", "confirmed", "declined", "expired", "not_exposed"]


router = APIRouter(prefix="/api/v1")


def actor(request: Request, identity: Annotated[Identity, Depends(get_identity)]):
    # Recheck authorization without consuming a prediction credit.
    if not identity.guest:
        role = firestore_role_lookup(request.app.state.db, identity)
        if role not in ("registered", "client"):
            raise HTTPException(403, "Access denied")
    return owner_key(identity)


def read_case(store, search_id, owner):
    doc = store.cases.document(str(search_id)).get()
    if not doc.exists:
        return None
    data = doc.to_dict()
    if data["owner_key"] != owner:
        raise HTTPException(404, "Business case not found")
    return data


def summary(data):
    decision = DecisionSnapshot.model_validate_json(data["decision"])
    history = data["outcomes"]
    outcome = OutcomeSnapshot.model_validate_json(history[-1]) if history else None
    return {
        "search_id": str(decision.search_id),
        "customer_id": str(decision.customer_id),
        "decision_id": str(decision.decision_id),
        "prediction_id": str(decision.prediction_id),
        "action": decision.action,
        "exposed": decision.exposed,
        "outcome_status": outcome.status if outcome else None,
        "revision": outcome.revision if outcome else 0,
        "y": outcome.y if outcome else None,
        "publication_pending": data["has_pending"],
    }


@router.get("/cases/{search_id}")
def get_case(search_id: UUID, request: Request,
             owner: Annotated[str, Depends(actor)]):
    data = read_case(request.app.state.store, search_id, owner)
    if data is None:
        raise HTTPException(404, "Business case not found")
    return summary(data)


@router.post("/decisions")
def commit_decision(body: DecisionRequest, request: Request,
                    owner: Annotated[str, Depends(actor)]):
    state = request.app.state
    receipt = state.receipts.verify(body.receipt, owner)
    search, prediction = receipt.search, receipt.prediction
    sid = search.search_id

    def existing():
        data = read_case(state.store, sid, owner)
        if data is not None:
            decision = DecisionSnapshot.model_validate_json(data["decision"])
            if decision.action != body.action or decision.prediction != prediction:
                raise HTTPException(409, "Conflicting decision")
        return data

    data = existing()
    if data is None:
        timestamp = now()
        decision = DecisionEvent(
            event_id=uuid5(sid, "decision-event"),
            decision_id=uuid5(sid, "decision"),
            occurred_at=timestamp,
            search_id=sid, customer_id=search.customer_id,
            observation_kind="simulation",
            prediction_id=prediction.prediction_id,
            action=body.action, exposed=body.action == "call_customer",
            policy_version="bank-demo-v1",
            expires_at=timestamp + timedelta(days=7) if body.action == "call_customer" else None,
            details={"action_cost_minor": 500 if body.action == "call_customer" else 0},
        )
        try:
            state.store.commit_decision(
                owner_key=owner, search=search, prediction=prediction, decision=decision,
            )
        except BusinessConflict:
            # Concurrent identical requests converge on the first commit.
            if existing() is None:
                raise HTTPException(409, "Conflicting decision")
        except PermissionError as exc:
            raise HTTPException(404, "Business case not found") from exc
        except ValidationError as exc:
            raise HTTPException(422, "Invalid decision") from exc
        data = existing()

    result = summary(data)
    log_event("business_decision_committed", search_id=str(sid), decision_id=result["decision_id"])
    return result


@router.post("/cases/{search_id}/outcomes")
def record_outcome(search_id: UUID, body: OutcomeRequest, request: Request,
                   owner: Annotated[str, Depends(actor)]):
    store = request.app.state.store

    def read():
        data = read_case(store, search_id, owner)
        if data is None:
            raise HTTPException(404, "Business case not found")
        return data

    def matching_retry(data):
        history = data["outcomes"]
        if body.revision <= len(history):
            event = OutcomeSnapshot.model_validate_json(history[body.revision - 1])
            if event.status != body.status:
                raise HTTPException(409, "Conflicting outcome revision")
            return True
        return False

    data = read()
    if not matching_retry(data):
        decision = DecisionSnapshot.model_validate_json(data["decision"])
        labels = {"pending": None, "confirmed": 1, "declined": 0,
                  "expired": 0, "not_exposed": None}
        y = labels[body.status]
        cost = 500 if decision.exposed else 0
        # Demonstration economics, not actual banking revenue.
        financials = Financials(
            currency="EUR", action_cost_minor=cost,
            conversion_value_minor=None if body.status == "pending" else (10000 if y == 1 else 0),
            conversion_cost_minor=None if body.status == "pending" else (200 if y == 1 else 0),
        )
        outcome = OutcomeEvent(
            event_id=uuid5(search_id, f"outcome-event-{body.revision}"),
            outcome_id=uuid5(search_id, "outcome"),
            occurred_at=now(),
            search_id=search_id, customer_id=decision.customer_id,
            observation_kind=decision.observation_kind,
            decision_id=decision.decision_id, revision=body.revision,
            status=body.status, y=y, financials=financials,
        )
        try:
            store.record_outcome(owner_key=owner, outcome=outcome)
        except BusinessConflict:
            if not matching_retry(read()):
                raise HTTPException(409, "Invalid outcome transition")
        except PermissionError as exc:
            raise HTTPException(404, "Business case not found") from exc
        except ValidationError as exc:
            raise HTTPException(422, "Invalid outcome") from exc
        data = read()
    result = summary(data)
    log_event("business_outcome_committed", search_id=str(search_id),
              revision=result["revision"], status=result["outcome_status"])
    return result
