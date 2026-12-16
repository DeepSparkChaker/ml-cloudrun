"""Shared raw input contract for training and online inference."""

from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

if TYPE_CHECKING:
    import pandas as pd


CONTRACT_VERSION = "bank-v1"

YesNoUnknown = Literal["yes", "no", "unknown"]


class Customer(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        hide_input_in_errors=True,
    )

    age: int = Field(ge=1, le=120)

    job: Literal[
        "admin.", "blue-collar", "entrepreneur", "housemaid",
        "management", "retired", "self-employed", "services",
        "student", "technician", "unemployed", "unknown",
    ]

    marital: Literal["married", "single", "divorced", "unknown"]

    education: Literal[
        "basic.4y", "basic.6y", "basic.9y", "high.school",
        "illiterate", "professional.course",
        "university.degree", "unknown",
    ]

    default: YesNoUnknown
    housing: YesNoUnknown
    loan: YesNoUnknown

    previous: int = Field(ge=0)
    pdays: int = Field(ge=0)  # 999 means never contacted.
    poutcome: Literal["success", "failure", "nonexistent"]

    emp_var_rate: float = Field(alias="emp.var.rate")
    cons_price_idx: float = Field(alias="cons.price.idx", gt=0)
    cons_conf_idx: float = Field(alias="cons.conf.idx")
    euribor3m: float
    nr_employed: float = Field(alias="nr.employed", gt=0)


FEATURES = tuple(Customer.model_json_schema()["properties"])


def validate_frame(frame: "pd.DataFrame") -> None:
    """Fail fast on invalid data without modifying the dataframe."""

    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Empty dataset or duplicate column names")

    missing = set(FEATURES) - set(frame.columns)

    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")

    rows = frame[list(FEATURES)].itertuples(
        index=False,
        name=None,
    )

    for position, row in enumerate(rows):
        try:
            Customer.model_validate(dict(zip(FEATURES, row)))

        except ValidationError as exc:
            fields = [
                ".".join(map(str, err["loc"]))
                for err in exc.errors(include_input=False)
            ]

            raise ValueError(
                f"Invalid row {position}: {fields}"
            ) from None