"""Build a frozen statistical reference from model training data."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml_cloudrun_demo.data_contract import (
    CONTRACT_VERSION,
    FEATURES,
    Customer,
    validate_frame,
)
from ml_cloudrun_demo.training import DATA, load_data


def feature_profile(series: pd.Series, schema: dict) -> dict:

    # Categorical distributions
    if "enum" in schema:
        counts = series.value_counts()

        return {
            "type": "categorical",
            "counts": {
                value: int(counts.get(value, 0))
                for value in schema["enum"]
            },
        }

    # Numerical distributions
    values = series.to_numpy(dtype=float)

    # Treat the special pdays value separately
    sentinel_count = 0

    if series.name == "pdays":
        sentinel_count = int((values == 999).sum())
        values = values[values != 999]

    result = {
        "type": "numeric",
        "sentinel_count": sentinel_count,
        "min": None,
        "max": None,
        "mean": None,
        "std": None,
        "quantiles": {},
        "bin_edges": [],
        "bin_counts": [],
    }

    if not values.size:
        return result

    quantiles = np.quantile(
        values, np.linspace(0, 1, 11)
    )

    lo = float(quantiles[0])
    hi = float(quantiles[-1])

    edges = np.unique(
        quantiles[(quantiles > lo) & (quantiles < hi)]
    )

    counts = np.bincount(
        np.searchsorted(edges, values, side="right"),
        minlength=len(edges) + 1,
    )

    result.update(
        min=lo,
        max=hi,
        mean=float(values.mean()),
        std=float(values.std()),
        quantiles={
            f"p{i * 10:02d}": float(q)
            for i, q in enumerate(quantiles)
        },
        bin_edges=edges.tolist(),
        bin_counts=counts.tolist(),
    )

    return result


def build_reference(
    data_path: Path,
    model_path: Path,
) -> dict:

    X, _, cut, digest = load_data(data_path)

    metadata = json.loads(
        model_path.with_suffix(".json").read_text()
    )

    model_hash = hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest()

    # Verify training lineage
    if (
        metadata["dataset_sha256"],
        metadata["train_rows"],
        metadata["artifact_sha256"],
    ) != (digest, cut, model_hash):
        raise ValueError(
            "Model, dataset or training split mismatch"
        )

    # Never use the test partition
    train = X.iloc[:cut]

    validate_frame(train)

    schema = Customer.model_json_schema()["properties"]

    return {
        "contract_version": CONTRACT_VERSION,
        "dataset_sha256": digest,
        "artifact_sha256": model_hash,
        "train_rows": len(train),
        "features": {
            name: feature_profile(train[name], schema[name])
            for name in FEATURES
        },
    }


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--model", type=Path, required=True
    )

    parser.add_argument(
        "--data", type=Path, default=DATA
    )

    args = parser.parse_args()

    reference = build_reference(args.data, args.model)

    output = args.model.with_suffix(".monitoring.json")

    payload = json.dumps(
        reference,
        indent=2,
        allow_nan=False,
    ) + "\n"

    # Prevent accidental replacement of a frozen reference
    with output.open("x", encoding="utf-8") as file:
        file.write(payload)

    print(f"Reference saved: {output}")
    print(f"Training rows: {reference['train_rows']}")


if __name__ == "__main__":
    main()