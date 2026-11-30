"""Train a small leakage-conscious baseline and persist the entire fitted pipeline.

Run from the repository root:
    PYTHONPATH=src uv run --group train python -m ml_cloudrun_demo.train_baseline
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from ml_cloudrun_demo.feature_config import BASELINE_COLUMNS, baseline_blocks
from ml_cloudrun_demo.pipeline_factory import PipelineFactory


ROOT = Path(__file__).resolve().parents[2]


def train(data_path: Path, output_path: Path) -> None:
    data = pd.read_csv(data_path, sep=";")
    required = set(BASELINE_COLUMNS) | {"y"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(
            f"Expected the UCI bank-additional dataset; missing: {sorted(missing)}"
        )

    # UCI bank-additional-full records are chronological. 70% train, 15% valid;
    # leave the final 15% untouched for a later one-time test evaluation.
    cut_train = int(len(data) * 0.70)
    cut_valid = int(len(data) * 0.85)
    X = data.loc[:, list(BASELINE_COLUMNS)]
    y = data["y"].eq("yes").astype("int8")

    pipe = PipelineFactory.build(
        feature_blocks=baseline_blocks(),
        model=LogisticRegression(solver="liblinear", max_iter=500, random_state=42),
    )
    pipe.fit(X.iloc[:cut_train], y.iloc[:cut_train])

    probabilities = pipe.predict_proba(X.iloc[cut_train:cut_valid])[:, 1]
    actual = y.iloc[cut_train:cut_valid]
    print(f"Train: {cut_train:,} | Validation: {cut_valid-cut_train:,} "
          f"| Reserved test: {len(data)-cut_valid:,}")
    print(f"Validation PR-AUC / AP: {average_precision_score(actual, probabilities):.4f}")
    if actual.nunique() == 2:
        print(f"Validation ROC-AUC: {roc_auc_score(actual, probabilities):.4f}")
    else:
        print("Validation ROC-AUC: undefined (only one target class)")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, output_path, compress=3)
    print(f"Saved complete fitted pipeline: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train pre-campaign bank baseline")
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/bank.csv")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "artifacts/baseline_pipeline.joblib")
    args = parser.parse_args()
    train(args.data, args.output)


if __name__ == "__main__":
    main()
