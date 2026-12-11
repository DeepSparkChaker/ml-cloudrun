
"""Versioned prediction event for monitoring and delayed outcomes."""

from datetime import datetime, timezone
from typing import Literal
from uuid import UUID, uuid4

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from ml_cloudrun_demo.data_contract import (
    CONTRACT_VERSION,
    Customer,
)


class PredictionEvent(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        frozen=True,
        hide_input_in_errors=True,
    )

    # Event identity
    event_type: Literal["prediction"] = "prediction"
    schema_version: Literal[1] = 1

    prediction_id: UUID = Field(default_factory=uuid4)

    predicted_at: AwareDatetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    # Observation and account identification
    source: Literal["interactive", "replay"] = "interactive"
    channel: Literal["ui", "api"] = "api"

    sample_id: UUID | None = None
    replay_run_id: UUID | None = None

    actor_key: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )

    # Model identity
    model_version: str = Field(min_length=1)

    artifact_sha256: str = Field(
        pattern=r"^[a-f0-9]{64}$"
    )

    contract_version: Literal["bank-v1"] = CONTRACT_VERSION

    # Prediction data
    features: Customer

    cvr: float = Field(ge=0, le=1)

    inference_ms: float = Field(ge=0)

    @model_validator(mode="after")
    def check_source(self):

        if self.source == "replay":

            if self.sample_id is None or self.replay_run_id is None:
                raise ValueError(
                    "Replay requires sample_id and replay_run_id"
                )

        elif self.sample_id is not None or self.replay_run_id is not None:
            raise ValueError(
                "Interactive events cannot have replay IDs"
            )

        return self

    def to_bytes(self) -> bytes:

        return self.model_dump_json(
            by_alias=True
        ).encode("utf-8")
