"""Authenticated business gateway for the independent ML service."""

import json
import os

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from threading import Lock
from time import perf_counter, time
from typing import Annotated, Literal
from uuid import UUID, uuid4, uuid5

import httpx

from fastapi import Depends, FastAPI, HTTPException, Request
from google.auth import jwt
from google.auth.transport.requests import Request as GoogleRequest
from google.cloud import firestore
from google.oauth2.id_token import fetch_id_token
from pydantic import BaseModel, ConfigDict, Field

from ml_cloudrun_demo.access_limits import (
    PredictionAccess,
    firestore_role_lookup,
)

from ml_cloudrun_demo.auth import (
    Identity,
    get_identity,
    init_auth,
)

from ml_cloudrun_demo.business_events import (
    ClickEvent, ImpressionEvent, PredictionEventV2, SearchEvent,
)
from ml_cloudrun_demo.business_actions import ReceiptCodec, actor, owner_key, router
from ml_cloudrun_demo.business_store import BusinessStore
from ml_cloudrun_demo.data_contract import Customer
from ml_cloudrun_demo.publisher import EventPublisher
from ml_cloudrun_demo.telemetry import elapsed_ms, log_event


# ============================================================
# 1. Reusable ML service client
# ============================================================

class MLClient:
    """Reuse HTTP connections and cache short-lived service ID tokens."""

    def __init__(self, url: str):

        self.url = url.rstrip("/")

        self.http = httpx.Client(
            timeout=httpx.Timeout(
                15.0,
                connect=3.0,
                read=float(
                    os.getenv("ML_READ_TIMEOUT_SECONDS", "45")
                ),
                pool=2.0,
            ),
            limits=httpx.Limits(
                max_connections=16,
                max_keepalive_connections=8,
            ),
            follow_redirects=False,
            trust_env=False,
        )

        self.lock = Lock()

        self.token = None
        self.expires_at = 0

    def _authorization(self):

        with self.lock:

            if (
                self.token is None
                or time() >= self.expires_at - 60
            ):

                token = fetch_id_token(
                    GoogleRequest(),
                    self.url,
                )

                # Read expiry only.
                # Cloud Run verifies the token itself.
                expiry = jwt.decode(
                    token,
                    verify=False,
                )["exp"]

                self.token = token
                self.expires_at = expiry

            return f"Bearer {self.token}"

    def predict(
        self,
        customer,
        *,
        search_id,
        customer_id,
        channel,
        explain,
    ):

        response = self.http.post(
            f"{self.url}/api/v1/predict",
            params={
                "explain": str(explain).lower()
            },
            headers={
                "Authorization": self._authorization(),
                "X-Search-ID": str(search_id),
                "X-Customer-ID": str(customer_id),
                "X-Observation-Kind": "simulation",
                "X-Client-Channel": channel,
            },
            json=customer.model_dump(
                mode="json",
                by_alias=True,
            ),
        )

        response.raise_for_status()

        return response.json()

    def close(self):
        self.http.close()


# ============================================================
# 2. Output contracts
# ============================================================

class SearchRequest(Customer):
    """Versioned business context; never forward extra fields to the ML API."""

    tenure_months: int | None = Field(default=None, ge=0, le=1200)
    customer_segment: str | None = Field(default=None, min_length=1, max_length=80)
    campaign_channel: str | None = Field(default=None, min_length=1, max_length=80)

    def ml_input(self) -> Customer:
        return Customer.model_validate(
            self.model_dump(
                include=set(Customer.model_fields),
                by_alias=True,
            )
        )


class Quota(BaseModel):

    role: Literal["guest", "registered", "client"]

    limit: int | None
    used: int | None
    remaining: int | None


class Explanation(BaseModel):

    base_value: float
    reference_cvr: float
    raw_cvr: float
    unit: str
    shap_values: dict[str, float]
    summary: str


class Recommendation(BaseModel):
    policy_version: Literal["bank-contact-v1"] = "bank-contact-v1"
    band: Literal["low", "moderate", "high"]
    message: str


def recommend_contact(cvr: float) -> Recommendation:
    """Versioned advisory policy; never commits a contact decision."""
    if cvr < 0.15:
        return Recommendation(band="low", message="Do not prioritize contacting this customer.")
    if cvr <= 0.20:
        return Recommendation(band="moderate", message="Consider contacting this customer.")
    return Recommendation(band="high", message="Prioritize contacting this customer.")


class BusinessPrediction(BaseModel):

    prediction_id: UUID
    search_id: UUID
    customer_id: UUID

    cvr: float
    model_version: str

    quota: Quota

    explanation: Explanation | None = None

    prediction_event: PredictionEventV2
    receipt: str


# ============================================================
# 3. Application startup and shutdown
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    init_auth()
    db = firestore.Client(project=os.environ["FIREBASE_PROJECT_ID"])
    ml = None
    publisher = None

    try:
        ml = MLClient(os.environ["ML_URL"])
        publisher = EventPublisher(
            project=os.environ["GCP_PROJECT_ID"],
            topic=os.environ["BUSINESS_TOPIC"],
        )
        app.state.access = PredictionAccess(
            lookup_role=lambda identity: firestore_role_lookup(db, identity)
        )
        app.state.ml = ml
        app.state.db = db
        app.state.store = BusinessStore(db)
        app.state.receipts = ReceiptCodec(os.environ["RECEIPT_SECRET"])
        app.state.business_publisher = publisher
        log_event("business_service_started")
        yield
    finally:
        try:
            if publisher is not None:
                publisher.close(timeout=5.0)
        finally:
            try:
                if ml is not None:
                    ml.close()
            finally:
                db.close()
                log_event("business_service_stopped")


# ============================================================
# 4. Application
# ============================================================

app = FastAPI(
    title="Bank Business API",
    version="2.2.0",
    lifespan=lifespan,
)


app.include_router(router)


@app.get("/health")
def health():

    return {
        "status": "ok",
        "service": "bank-api",
    }


# ============================================================
# 5. Business prediction endpoint
# ============================================================

@app.post(
    "/api/v1/predict",
    response_model=BusinessPrediction,
)
def predict(
    search_request: SearchRequest,
    request: Request,
    identity: Annotated[
        Identity,
        Depends(get_identity),
    ],
    explain: bool = False,
):

    start = perf_counter()

    state = request.app.state

    channel = (
        "ui"
        if request.headers.get("X-Client-Channel") == "ui"
        else "api"
    )

    # --------------------------------------------------------
    # 5.1. Lightweight access control
    # --------------------------------------------------------

    access_start = perf_counter()

    try:

        quota = state.access.reserve(identity)

    except HTTPException as exc:

        log_event(
            "prediction_rejected",
            severity="WARNING",
            status_code=exc.status_code,
            channel=channel,
        )

        raise

    except Exception as exc:

        log_event(
            "access_failed",
            severity="ERROR",
            error_type=type(exc).__name__,
        )

        raise HTTPException(
            503,
            "Access service unavailable",
        ) from exc

    access_ms = elapsed_ms(access_start)

    # --------------------------------------------------------
    # 5.2. Business observation identifiers
    # --------------------------------------------------------

    # Synthetic identifiers for our demonstration.
    # A real business backend supplies the actual customer ID.

    customer = search_request.ml_input()
    search_id = uuid4()
    customer_id = uuid4()
    search = SearchEvent(
        occurred_at=datetime.now(timezone.utc),
        search_id=search_id, customer_id=customer_id,
        observation_kind="simulation", context_version="bank-demo-v2",
        context=search_request.model_dump(mode="json", by_alias=True, exclude_none=True),
    )

    # Independent denominator for accepted search attempts.
    log_event(
        "search_created", event_id=str(search.event_id),
        search_id=str(search.search_id), channel=channel,
        observation_kind=search.observation_kind,
    )

    # --------------------------------------------------------
    # 5.3. Call independent ML service
    # --------------------------------------------------------

    ml_start = perf_counter()

    try:

        data = state.ml.predict(
            customer,
            search_id=search_id,
            customer_id=customer_id,
            channel=channel,
            explain=explain,
        )

        ml_http_ms = elapsed_ms(ml_start)

        # Restore the exact event generated by the ML service.

        event = PredictionEventV2.model_validate_json(
            json.dumps(data["prediction_event"])
        )

        # ----------------------------------------------------
        # 5.4. Verify prediction and business consistency
        # ----------------------------------------------------

        if (
            event.search_id != search_id
            or event.customer_id != customer_id
            or event.observation_kind != "simulation"
            or event.source != "interactive"
            or event.channel != channel
            or event.features != customer
            or str(event.prediction_id) != data["prediction_id"]
            or event.cvr != data["cvr"]
            or event.model_version != data["model_version"]
            or event.artifact_sha256 != data["artifact_sha256"]
        ):

            raise ValueError("Inconsistent ML response")

        result = BusinessPrediction(
            prediction_id=event.prediction_id,
            search_id=search_id,
            customer_id=customer_id,
            cvr=event.cvr,
            model_version=event.model_version,
            quota=quota,
            explanation=data.get("explanation"),
            prediction_event=event,
            receipt=state.receipts.issue(owner_key(identity), search, event),
        )

    except httpx.TimeoutException as exc:

        log_event(
            "ml_call_failed",
            severity="ERROR",
            status_code=504,
            search_id=str(search_id),
            error_type=type(exc).__name__,
        )

        raise HTTPException(
            504,
            "ML service timed out",
        ) from exc

    except Exception as exc:

        log_event(
            "ml_call_failed",
            severity="ERROR",
            status_code=502,
            search_id=str(search_id),
            error_type=type(exc).__name__,
        )

        raise HTTPException(
            502,
            "ML service unavailable",
        ) from exc

    finally:
        # Publish once, after the ML attempt, even if ML failed.
        # Best effort: no Firestore write and no Pub/Sub ACK wait.
        try:
            submitted = state.business_publisher.publish(search)
            if not submitted:
                log_event(
                    "search_publication_rejected", severity="WARNING",
                    event_id=str(search.event_id), search_id=str(search.search_id),
                )
        except Exception as exc:
            log_event(
                "search_publication_failed", severity="WARNING",
                event_id=str(search.event_id), search_id=str(search.search_id),
                error_type=type(exc).__name__,
            )

    # --------------------------------------------------------
    # 5.5. Operational telemetry
    # --------------------------------------------------------

    log_event(
        "business_prediction_completed",
        prediction_id=str(event.prediction_id),
        search_id=str(search_id),
        model_version=event.model_version,
        role=quota["role"],
        channel=channel,
        access_ms=access_ms,
        ml_http_ms=ml_http_ms,
        inference_ms=event.inference_ms,
        prediction_ms=elapsed_ms(start),
    )

    # --------------------------------------------------------
    # 5.6. Return immediately
    # --------------------------------------------------------

    return result


# ============================================================
# 6. Behavioral interactions and on-demand advice
# ============================================================

class InteractionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    receipt: str = Field(min_length=1, max_length=32768)
    impression_id: UUID


class ImpressionRequest(InteractionRequest):
    target: Literal["prediction_result", "recommendation"]


class RecommendationRequest(InteractionRequest):
    click_id: UUID


def publish_interaction(state, event) -> bool:
    """Best-effort submission; never wait for acknowledgement."""
    fields = {
        "event_id": str(event.event_id),
        "event_type": event.event_type,
        "search_id": str(event.search_id),
        "prediction_id": str(event.prediction_id),
    }
    log_event("interaction_created", **fields)
    try:
        submitted = state.business_publisher.publish(event)
        if submitted:
            return True
        log_event("interaction_publication_rejected", severity="WARNING", **fields)
    except Exception as exc:
        log_event("interaction_publication_failed", severity="WARNING",
                  error_type=type(exc).__name__, **fields)
    return False


@app.post("/api/v1/impressions")
def record_impression(
    body: ImpressionRequest,
    request: Request,
    owner: Annotated[str, Depends(actor)],
):
    state = request.app.state
    receipt = state.receipts.verify(body.receipt, owner)
    prediction = receipt.prediction
    event = ImpressionEvent(
        event_id=uuid5(prediction.prediction_id, f"impression:{body.impression_id}"),
        impression_id=body.impression_id,
        search_id=receipt.search.search_id,
        customer_id=receipt.search.customer_id,
        observation_kind=receipt.search.observation_kind,
        prediction_id=prediction.prediction_id,
        target=body.target,
    )
    return {
        "impression_id": str(event.impression_id),
        "event_id": str(event.event_id),
        "telemetry_submitted": publish_interaction(state, event),
    }


@app.post("/api/v1/recommendations")
def get_recommendation(
    body: RecommendationRequest,
    request: Request,
    owner: Annotated[str, Depends(actor)],
):
    state = request.app.state
    receipt = state.receipts.verify(body.receipt, owner)
    prediction = receipt.prediction
    recommendation = recommend_contact(prediction.cvr)

    # A click requests advice; it is not a contact decision or proof of display.
    event = ClickEvent(
        event_id=uuid5(prediction.prediction_id, f"click:{body.click_id}"),
        impression_id=body.impression_id,
        search_id=receipt.search.search_id,
        customer_id=receipt.search.customer_id,
        observation_kind=receipt.search.observation_kind,
        prediction_id=prediction.prediction_id,
        action="request_recommendation",
        recommendation_policy_version=recommendation.policy_version,
        recommendation_band=recommendation.band,
    )
    submitted = publish_interaction(state, event)
    return {
        "prediction_id": str(prediction.prediction_id),
        "recommendation": recommendation,
        "click_id": str(body.click_id),
        "event_id": str(event.event_id),
        "telemetry_submitted": submitted,
    }
