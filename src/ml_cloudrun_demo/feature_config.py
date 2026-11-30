"""Baseline feature choices: customize these blocks, never the factory."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASELINE_COLUMNS = (
    "age", "job", "marital", "education", "default", "housing", "loan"
)
HISTORY_COLUMNS = ("previous", "pdays", "poutcome")
CHALLENGER_COLUMNS = BASELINE_COLUMNS + HISTORY_COLUMNS

def numeric_pipeline() -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])


def categorical_pipeline() -> Pipeline:
    # Keep the literal "unknown" label: it is not the same as a missing value.
    return Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=True,
                                 dtype=np.float32)),
    ])


def baseline_blocks() -> dict:
    """Fresh independent transformers: one config entry per original feature."""
    return {
        "age": (["age"], numeric_pipeline()),
        **{
            column: ([column], categorical_pipeline())
            for column in BASELINE_COLUMNS
            if column != "age"
        },
    }
