"""Private ML inference service; Cloud Run IAM authenticates callers."""

import hashlib
import os

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal
from uuid import UUID, uuid4

import joblib
import pandas as pd

from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import AwareDatetime, BaseModel, Field

from ml_cloudrun_demo.business_events import (
    ObservationKind,
    PredictionEventV2,
)

from ml_cloudrun_demo.data_contract import (
    CONTRACT_VERSION,
    Customer,
)

from ml_cloudrun_demo.explainability import Explainer
from ml_cloudrun_demo.publisher import PredictionPublisher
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

MODEL_VERSION = os.getenv(
    "MODEL_VERSION",
    MODEL_PATH.stem,
)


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


class Prediction(BaseModel):

    prediction_id: UUID

    cvr: float = Field(
        ge=0,
        le=1,
        allow_inf_nan=False,
    )

    model_version: str
    artifact_sha256: str
    predicted_at: AwareDatetime

    explanation: Explanation | None = None

    # Business callers can persist the exact event for recovery.
    prediction_event: PredictionEventV2 | None = None


# ============================================================
# 3. Application startup and shutdown
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    start = perf_counter()

    # Load the trained model.
    model = joblib.load(MODEL_PATH)

    columns = tuple(model.feature_names_in_)

    if set(model.classes_) != {0, 1}:

        raise RuntimeError(
            "Expected binary classes 0 and 1"
        )

    # Validate model and API schemas.
    schema = Customer.model_json_schema()["properties"]

    if not columns or len(set(columns)) != len(columns):

        raise RuntimeError(
            "Invalid model feature columns"
        )

    if not set(columns).issubset(schema):

        raise RuntimeError(
            "Model and API schemas do not match"
        )

    # Store model and metadata.
    app.state.model = model
    app.state.columns = columns

    app.state.positive_index = (
        list(model.classes_).index(1)
    )

    app.state.artifact_sha256 = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    # Initialize SHAP.
    app.state.explainer = Explainer(
        model,
        MODEL_PATH,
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

        log_event(
            "service_stopped",
            model_version=MODEL_VERSION,
        )


# ============================================================
# 4. Application
# ============================================================

app = FastAPI(
    title="Bank Marketing ML Inference API",
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():

    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
    }


# ============================================================
# 5. ML inference endpoint
# ============================================================

@app.post(
    "/api/v1/predict",
    response_model=Prediction,
    response_model_exclude_none=True,
)
def predict(
    customer: Customer,
    request: Request,
    explain: bool = False,

    search_id: Annotated[
        UUID | None,
        Header(alias="X-Search-ID"),
    ] = None,

    customer_id: Annotated[
        UUID | None,
        Header(alias="X-Customer-ID"),
    ] = None,

    observation_kind: Annotated[
        ObservationKind | None,
        Header(alias="X-Observation-Kind"),
    ] = None,
):

    # --------------------------------------------------------
    # 5.1. Validate optional business linkage
    # --------------------------------------------------------

    link = (
        search_id,
        customer_id,
        observation_kind,
    )

    linked = any(
        value is not None
        for value in link
    )

    if linked and any(
        value is None
        for value in link
    ):

        raise HTTPException(
            422,
            "All three business headers are required",
        )

    start = perf_counter()

    state = request.app.state

    prediction_id = uuid4()

    channel: Literal["ui", "api"] = (
        "ui"
        if request.headers.get("X-Client-Channel") == "ui"
        else "api"
    )

    fields = {
        "prediction_id": str(prediction_id),
        "model_version": MODEL_VERSION,
        "channel": channel,
        "source": "interactive",
        "business_linked": linked,
        "observation_kind": observation_kind,
    }

    # --------------------------------------------------------
    # 5.2. Model inference and explanation
    # --------------------------------------------------------

    stage = "inference"

    try:

        X = pd.DataFrame(
            [customer.model_dump(by_alias=True)],
            columns=list(state.columns),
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

        # ----------------------------------------------------
        # 5.3. Create versioned prediction event
        # ----------------------------------------------------

        stage = "event_contract"

        event = PredictionEventV2(
            prediction_id=prediction_id,
            predicted_at=predicted_at,
            features=customer,
            model_input_columns=state.columns,
            model_version=MODEL_VERSION,
            artifact_sha256=state.artifact_sha256,
            cvr=float(p),
            inference_ms=inference_ms,
            channel=channel,
            search_id=search_id,
            customer_id=customer_id,
            observation_kind=observation_kind,
        )

        # ----------------------------------------------------
        # 5.4. Prepare HTTP response
        # ----------------------------------------------------

        stage = "response"

        prediction = Prediction(
            prediction_id=event.prediction_id,
            cvr=event.cvr,
            model_version=event.model_version,
            artifact_sha256=event.artifact_sha256,
            predicted_at=event.predicted_at,
            explanation=explanation,
            prediction_event=event if linked else None,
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
    # 5.5. Operational telemetry
    # --------------------------------------------------------

    log_event(
        "prediction_completed",
        inference_ms=inference_ms,
        shap_ms=shap_ms,
        prediction_ms=elapsed_ms(start),
        explain=explain,
        **fields,
    )

    # --------------------------------------------------------
    # 5.6. Asynchronous prediction event publication
    # --------------------------------------------------------

    try:

        state.publisher.publish(event)

    except Exception as exc:

        log_event(
            "prediction_event_failed",
            severity="WARNING",
            error_type=type(exc).__name__,
            **fields,
        )

    # --------------------------------------------------------
    # 5.7. Return without waiting for Pub/Sub acknowledgment
    # --------------------------------------------------------

    return prediction