"""Self-contained business events using original versioned contracts."""

from typing import Literal
from uuid import UUID

from pydantic import model_validator

from ml_cloudrun_demo.business_events import (
    DecisionEvent,
    OutcomeEvent,
    PredictionEventV2,
    SearchEvent,
)


def link(event):

    return (
        event.search_id,
        event.customer_id,
        event.observation_kind,
    )


class DecisionSnapshot(DecisionEvent):

    schema_version: Literal[2] = 2

    search: SearchEvent
    prediction: PredictionEventV2

    @model_validator(mode="after")
    def check_snapshot(self):

        if not (
            link(self)
            == link(self.search)
            == link(self.prediction)
        ):
            raise ValueError(
                "Business identifiers do not match"
            )

        if self.prediction_id != self.prediction.prediction_id:

            raise ValueError(
                "Prediction ID does not match"
            )

        if self.prediction.source != "interactive":

            raise ValueError(
                "Replay is not a business prediction"
            )

        if not (
            self.search.occurred_at
            <= self.prediction.predicted_at
            <= self.occurred_at
        ):
            raise ValueError(
                "Invalid event chronology"
            )

        return self


class OutcomeSnapshot(OutcomeEvent):

    schema_version: Literal[2] = 2

    prediction_id: UUID
    decision: DecisionSnapshot

    @model_validator(mode="after")
    def check_snapshot(self):

        d = self.decision

        if (
            link(self) != link(d)
            or self.decision_id != d.decision_id
            or self.prediction_id != d.prediction_id
        ):
            raise ValueError(
                "Outcome does not match decision"
            )

        if self.occurred_at < d.occurred_at:

            raise ValueError(
                "Outcome precedes decision"
            )

        if self.status == "not_exposed" and d.exposed:

            raise ValueError(
                "Decision was exposed"
            )

        if not d.exposed and self.status != "not_exposed":

            raise ValueError(
                "Unexposed decision has no observed label"
            )

        if self.status == "expired" and (
            d.expires_at is None
            or self.occurred_at < d.expires_at
        ):
            raise ValueError(
                "Conversion window has not expired"
            )

        return self