
"""FastAPI service for CVR prediction, SHAP and user authentication."""

import os
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Annotated

import joblib
import pandas as pd

from fastapi import FastAPI, Request, HTTPException, Depends
from pydantic import BaseModel, ConfigDict, Field

from ml_cloudrun_demo.explainability import Explainer
from ml_cloudrun_demo.auth import (
    Identity,
    init_auth,
    get_identity,
)


logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        str(ROOT / "artifacts/baseline_v1.joblib"),
    )
)

MODEL_VERSION = os.getenv("MODEL_VERSION", MODEL_PATH.stem)


# ============================================================
# 1. Input contract — common to both models
# ============================================================

class Customer(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    age: int = Field(ge=1, le=120)
    job: str
    marital: str
    education: str
    default: str
    housing: str
    loan: str

    previous: int = Field(ge=0)
    pdays: int = Field(ge=0)
    poutcome: str

    emp_var_rate: float = Field(alias="emp.var.rate")
    cons_price_idx: float = Field(alias="cons.price.idx")
    cons_conf_idx: float = Field(alias="cons.conf.idx")
    euribor3m: float
    nr_employed: float = Field(alias="nr.employed")


# ============================================================
# 2. Output contract
# ============================================================

class Explanation(BaseModel):
    base_value: float
    reference_cvr: float = Field(ge=0, le=1)
    raw_cvr: float = Field(ge=0, le=1)
    unit: str
    shap_values: dict[str, float]
    summary: str


class Prediction(BaseModel):
    cvr: float = Field(ge=0, le=1)
    model_version: str
    explanation: Explanation | None = None


# ============================================================
# 3. Initialize authentication and load model at startup
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    # Initialize Firebase Admin SDK
    init_auth()

    # Load trained model
    model = joblib.load(MODEL_PATH)
    columns = list(model.feature_names_in_)

    # Validate binary classification
    if set(model.classes_) != {0, 1}:
        raise RuntimeError("Expected binary classes 0 and 1")

    # Validate model and API schemas
    schema = Customer.model_json_schema()["properties"]

    if not set(columns).issubset(schema):
        raise RuntimeError("Model and API schemas do not match")

    # Store model and metadata in application state
    app.state.model = model
    app.state.columns = columns
    app.state.positive_index = list(model.classes_).index(1)

    # Initialize SHAP explainer
    app.state.explainer = Explainer(model, MODEL_PATH)

    yield


# ============================================================
# 4. Application
# ============================================================

app = FastAPI(
    title="Bank Marketing API",
    version="1.0.0",
    lifespan=lifespan,
)


# ============================================================
# 5. Health check
# ============================================================

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
    }


# ============================================================
# 6. Authenticated inference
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

    # Visitor identity has already been resolved by get_identity().
    # Firestore role verification and quota enforcement will
    # be added here in the next step.

    state = request.app.state

    # Convert validated input into model-compatible DataFrame
    X = pd.DataFrame(
        [customer.model_dump(by_alias=True)],
        columns=state.columns,
    )

    try:
        # Predict positive-class probability
        p = state.model.predict_proba(X)[
            0, state.positive_index
        ]

        # Return prediction and optional SHAP explanation
        return Prediction(
            cvr=float(p),
            model_version=MODEL_VERSION,
            explanation=(
                state.explainer.explain(X)
                if explain
                else None
            ),
        )

    except Exception as error:
        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed",
        ) from error
