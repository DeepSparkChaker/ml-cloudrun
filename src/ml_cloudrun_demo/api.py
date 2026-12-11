"""FastAPI service for authenticated CVR prediction and monitoring."""

import hashlib
import os

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Annotated
from uuid import UUID, uuid4

import joblib
import pandas as pd

from fastapi import Depends, FastAPI, HTTPException, Request
from google.cloud import firestore
from pydantic import BaseModel, Field

from ml_cloudrun_demo.auth import (
    Identity,
    get_identity,
    init_auth,
)
from ml_cloudrun_demo.data_contract import (
    CONTRACT_VERSION,
    Customer,
)
from ml_cloudrun_demo.events import PredictionEvent
from ml_cloudrun_demo.explainability import Explainer
from ml_cloudrun_demo.publisher import PredictionPublisher
from ml_cloudrun_demo.quota import reserve_quota
from ml_cloudrun_demo.telemetry import elapsed_ms, log_event


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        str(ROOT / "artifacts/baseline_v1.joblib"),
    )
)

MODEL_VERSION = os.getenv("MODEL_VERSION", MODEL_PATH.stem)


# ============================================================
# 2. Output contracts
# ============================================================

class Explanation(BaseModel):
    base_value: float
    reference_cvr: float = Field(ge=0, le=1)
    raw_cvr: float = Field(ge=0, le=1)
    unit: str
    shap_values: dict[str, float]
    summary: str


class Quota(BaseModel):
    role: str
    limit: int = Field(ge=0)
    used: int = Field(ge=0)
    remaining: int = Field(ge=0)


class Prediction(BaseModel):
    prediction_id: UUID
    cvr: float = Field(ge=0, le=1, allow_inf_nan=False)
    model_version: str
    quota: Quota
    explanation: Explanation | None = None


# ============================================================
# 3. Application startup and shutdown
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    start = perf_counter()

    init_auth()

    # Load trained model.
    model = joblib.load(MODEL_PATH)
    columns = list(model.feature_names_in_)

    if set(model.classes_) != {0, 1}:
        raise RuntimeError("Expected binary classes 0 and 1")

    # Validate model and API schemas.
    schema = Customer.model_json_schema()["properties"]

    if not set(columns).issubset(schema):
        raise RuntimeError("Model and API schemas do not match")

    # Store model and metadata.
    app.state.model = model
    app.state.columns = columns
    app.state.positive_index = list(model.classes_).index(1)

    app.state.artifact_sha256 = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    # Initialize SHAP.
    app.state.explainer = Explainer(model, MODEL_PATH)

    # Initialize reusable Firestore client.
    app.state.db = firestore.Client(
        project=os.environ["FIREBASE_PROJECT_ID"]
    )

    # Initialize reusable Pub/Sub publisher.
    app.state.publisher = PredictionPublisher(
        project=os.environ["GCP_PROJECT_ID"],
        topic=os.environ["PUBSUB_TOPIC"],
    )

    log_event(
        "service_started",
        model_version=MODEL_VERSION,
        artifact_sha256=app.state.artifact_sha256,
        contract_version=CONTRACT_VERSION,
        startup_ms=elapsed_ms(start),
    )

    try:
        yield

    finally:

        app.state.publisher.close(timeout=5.0)
        app.state.db.close()

        log_event(
            "service_stopped",
            model_version=MODEL_VERSION,
        )


# ============================================================
# 4. Application
# ============================================================

app = FastAPI(
    title="Bank Marketing API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():

    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
    }


# ============================================================
# 5. Authenticated inference
# ============================================================

@app.post(
    "/api/v1/predict",
    response_model=Prediction,
    response_model_exclude_none=True,
)
def predict(
    customer: Customer,
    request: Request,
    identity: Annotated[Identity, Depends(get_identity)],
    explain: bool = False,
):

    start = perf_counter()
    state = request.app.state

    prediction_id = uuid4()

    channel = (
        "ui"
        if request.headers.get("X-Client-Channel") == "ui"
        else "api"
    )

    fields = {
        "prediction_id": str(prediction_id),
        "model_version": MODEL_VERSION,
        "channel": channel,
        "source": "interactive",
    }

    # --------------------------------------------------------
    # 5.1. Reserve prediction quota
    # --------------------------------------------------------

    quota_start = perf_counter()

    try:
        quota = reserve_quota(state.db, identity)

    except HTTPException as exc:

        log_event(
            "prediction_rejected",
            severity="WARNING",
            stage="quota",
            status_code=exc.status_code,
            quota_ms=elapsed_ms(quota_start),
            **fields,
        )

        raise

    except Exception as exc:

        log_event(
            "prediction_failed",
            severity="ERROR",
            stage="quota",
            status_code=503,
            error_type=type(exc).__name__,
            **fields,
        )

        raise HTTPException(
            503,
            "Prediction service temporarily unavailable.",
        ) from exc

    quota_ms = elapsed_ms(quota_start)

    # --------------------------------------------------------
    # 5.2. Model inference and explanation
    # --------------------------------------------------------

    stage = "inference"

    try:

        X = pd.DataFrame(
            [customer.model_dump(by_alias=True)],
            columns=state.columns,
        )

        inference_start = perf_counter()

        p = state.model.predict_proba(X)[
            0, state.positive_index
        ]

        inference_ms = elapsed_ms(inference_start)

        predicted_at = datetime.now(timezone.utc)

        # Optional SHAP explanation.
        explanation = None
        shap_ms = None

        if explain:

            stage = "explanation"

            shap_start = perf_counter()

            explanation = state.explainer.explain(X)

            shap_ms = elapsed_ms(shap_start)

        # Prepare HTTP response.
        stage = "response"

        prediction = Prediction(
            prediction_id=prediction_id,
            cvr=float(p),
            model_version=MODEL_VERSION,
            quota=quota,
            explanation=explanation,
        )

    except Exception as exc:

        log_event(
            "prediction_failed",
            severity="ERROR",
            stage=stage,
            status_code=500,
            error_type=type(exc).__name__,
            **fields,
        )

        raise HTTPException(
            500,
            "Prediction failed",
        ) from exc

    # --------------------------------------------------------
    # 5.3. Operational telemetry
    # --------------------------------------------------------

    log_event(
        "prediction_completed",
        quota_ms=quota_ms,
        inference_ms=inference_ms,
        shap_ms=shap_ms,
        prediction_ms=elapsed_ms(start),
        explain=explain,
        role=prediction.quota.role,
        **fields,
    )

    # --------------------------------------------------------
    # 5.4. Asynchronous prediction event publication
    # --------------------------------------------------------

    try:

        event = PredictionEvent(
            prediction_id=prediction.prediction_id,
            predicted_at=predicted_at,
            features=customer,
            model_version=MODEL_VERSION,
            artifact_sha256=state.artifact_sha256,
            cvr=prediction.cvr,
            inference_ms=inference_ms,
            channel=channel,
        )

        state.publisher.publish(event)

    except Exception as exc:

        log_event(
            "prediction_event_failed",
            severity="WARNING",
            error_type=type(exc).__name__,
            **fields,
        )

    # --------------------------------------------------------
    # 5.5. Return without waiting for Pub/Sub acknowledgment
    # --------------------------------------------------------

    return prediction