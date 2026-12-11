"""Versioned contracts for business context, decisions and outcomes."""

import json
from datetime import datetime, timezone
from typing import Literal
from uuid import UUID, uuid4

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from ml_cloudrun_demo.events import PredictionEvent


ObservationKind = Literal["live", "simulation"]


# ============================================================
# 1. Extended ML prediction event
# ============================================================

class PredictionEventV2(PredictionEvent):
    """Existing prediction contract with optional business linkage."""

    schema_version: Literal[2] = 2
    model_name: Literal["bank-cvr"] = "bank-cvr"

    model_input_columns: tuple[str, ...] = Field(min_length=1)

    search_id: UUID | None = None
    customer_id: UUID | None = None
    observation_kind: ObservationKind | None = None

    @model_validator(mode="after")
    def check_business_link(self):

        link = (
            self.search_id,
            self.customer_id,
            self.observation_kind,
        )

        if any(v is not None for v in link):

            if self.source == "replay" or any(
                v is None for v in link
            ):
                raise ValueError(
                    "Business linkage must be complete and non-replay"
                )

        columns = self.model_input_columns
        available = self.features.model_dump(by_alias=True)

        if (
            len(set(columns)) != len(columns)
            or not set(columns) <= available.keys()
        ):
            raise ValueError("Invalid model input columns")

        return self


# ============================================================
# 2. Shared business event contract
# ============================================================

class BusinessEvent(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        frozen=True,
        hide_input_in_errors=True,
    )

    schema_version: Literal[1] = 1

    event_id: UUID = Field(default_factory=uuid4)

    occurred_at: AwareDatetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    search_id: UUID
    customer_id: UUID
    observation_kind: ObservationKind

    def to_bytes(self) -> bytes:

        return self.model_dump_json(
            by_alias=True
        ).encode("utf-8")


# ============================================================
# 3. Complete business context
# ============================================================

class SearchEvent(BusinessEvent):

    event_type: Literal["search"] = "search"

    context_version: str = Field(min_length=1)

    context: dict[str, JsonValue] = Field(min_length=1)

    @field_validator("context")
    @classmethod
    def validate_context(cls, value):

        json.dumps(value, allow_nan=False)

        return value


# ============================================================
# 4. Business decision
# ============================================================

class DecisionEvent(BusinessEvent):

    event_type: Literal["decision"] = "decision"

    decision_id: UUID = Field(default_factory=uuid4)

    prediction_id: UUID

    policy_version: str = Field(min_length=1)

    action: Literal[
        "call_customer",
        "no_contact",
        "display_offer",
    ]

    exposed: bool

    expires_at: AwareDatetime | None = None

    details: dict[str, JsonValue] = Field(
        default_factory=dict
    )

    @field_validator("details")
    @classmethod
    def validate_details(cls, value):

        json.dumps(value, allow_nan=False)

        return value

    @model_validator(mode="after")
    def check_decision(self):

        if self.action == "no_contact" and self.exposed:

            raise ValueError(
                "No-contact decision cannot be exposed"
            )

        if self.action == "display_offer" and not self.exposed:

            raise ValueError(
                "Displayed offer must be exposed"
            )

        if (
            self.expires_at is not None
            and self.expires_at < self.occurred_at
        ):
            raise ValueError("Expiration precedes decision")

        return self


# ============================================================
# 5. Business financial information
# ============================================================

class Financials(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
    )

    currency: str = Field(pattern=r"^[A-Z]{3}$")

    conversion_value_minor: int | None = Field(
        default=None,
        ge=0,
    )

    action_cost_minor: int | None = Field(
        default=None,
        ge=0,
    )

    conversion_cost_minor: int | None = Field(
        default=None,
        ge=0,
    )

    @property
    def net_value_minor(self) -> int | None:

        value = self.conversion_value_minor
        action = self.action_cost_minor
        cost = self.conversion_cost_minor

        if value is None or action is None or cost is None:
            return None

        return value - action - cost


# ============================================================
# 6. Delayed business outcome
# ============================================================

class OutcomeEvent(BusinessEvent):

    event_type: Literal["outcome"] = "outcome"

    outcome_id: UUID = Field(default_factory=uuid4)

    decision_id: UUID

    revision: int = Field(default=1, ge=1)

    status: Literal[
        "pending",
        "confirmed",
        "declined",
        "expired",
        "not_exposed",
    ]

    y: int | None = Field(
        default=None,
        ge=0,
        le=1,
    )

    business_reference: str | None = Field(
        default=None,
        min_length=1,
    )

    financials: Financials | None = None

    @model_validator(mode="after")
    def check_label(self):

        expected = {
            "pending": None,
            "confirmed": 1,
            "declined": 0,
            "expired": 0,
            "not_exposed": None,
        }

        if self.y != expected[self.status]:

            raise ValueError(
                "Outcome status and label do not match"
            )

        return self

# ============================================================
# 7. Behavioral events (independent of business outcomes)
# ============================================================

class ImpressionEvent(BusinessEvent):
    event_type: Literal["impression"] = "impression"
    impression_id: UUID = Field(default_factory=uuid4)
    prediction_id: UUID
    offer_id: UUID | None = None
    target: Literal[
        "prediction_result", "recommendation", "flight_offer", "property", "product",
    ]


class ClickEvent(BusinessEvent):
    event_type: Literal["click"] = "click"
    impression_id: UUID
    prediction_id: UUID
    offer_id: UUID | None = None
    action: Literal[
        "view_details", "select_offer", "select_contact", "select_no_contact",
        "start_checkout", "request_recommendation",
    ]
    recommendation_policy_version: str | None = Field(default=None, min_length=1)
    recommendation_band: Literal["low", "moderate", "high"] | None = None
