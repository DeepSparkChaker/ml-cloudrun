"""Compare fixed candidates on development CV, then score saved models on test."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit, StratifiedKFold, cross_validate
from ml_cloudrun_demo.model_config import SEED
from ml_cloudrun_demo.training import ARTIFACTS, DATA, load_data, load_model, predict
from ml_cloudrun_demo.calibration_utils import probability_scores


def compare(models, X_dev, y_dev):
    rows = []
    scoring = {"log_loss": "neg_log_loss", "brier": "neg_brier_score",
               "roc_auc": "roc_auc", "average_precision": "average_precision"}
    splitters = {"time_series": TimeSeriesSplit(5),
                 "stratified": StratifiedKFold(5, shuffle=True, random_state=SEED)}
    for strategy, cv in splitters.items():
        folds = list(cv.split(X_dev, y_dev))
        for tr, va in folds:
            if y_dev.iloc[tr].nunique() != 2 or y_dev.iloc[va].nunique() != 2:
                raise ValueError(f"{strategy}: a fold lacks a target class")
        for name, model in models.items():
            scores = cross_validate(model, X_dev[list(model.feature_names_in_)], y_dev,
                                    cv=folds, scoring=scoring, error_score="raise")
            rows.append(dict(strategy=strategy, model=name,
                log_loss=-scores["test_log_loss"].mean(),
                log_loss_std=scores["test_log_loss"].std(ddof=1),
                brier=-scores["test_brier"].mean(), roc_auc=scores["test_roc_auc"].mean(),
                average_precision=scores["test_average_precision"].mean()))
    return pd.DataFrame(rows).set_index(["strategy", "model"])


def select_winner(summary, tolerance=0.001):
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid selection tolerance")
    if not np.isfinite(summary.to_numpy()).all():
        raise ValueError("Invalid CV scores")
    temporal = summary.loc["time_series"]
    eligible = temporal[temporal.log_loss <= temporal.log_loss.min() + tolerance].copy()
    eligible["stratified_loss"] = summary.loc["stratified", "log_loss"]
    return eligible.sort_values(["stratified_loss", "brier", "log_loss"]).index[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--baseline", default=ARTIFACTS / "baseline_v1.joblib")
    parser.add_argument("--challenger", default=ARTIFACTS / "challenger_v2.joblib")
    parser.add_argument("--calibrated", help="Optional calibrated artifact, test reporting only")
    parser.add_argument("--report", type=Path, default=ARTIFACTS / "comparison.csv")
    args = parser.parse_args()
    X, y, cut, digest = load_data(args.data)
    models = {"Baseline": load_model(args.baseline, digest, cut),
              "Challenger": load_model(args.challenger, digest, cut)}
    cv = compare(models, X.iloc[:cut], y.iloc[:cut])
    winner = select_winner(cv)
    print(cv.round(5), "\nCV winner:", winner)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    cv.to_csv(args.report.with_name(args.report.stem + "_cv.csv"))
    args.report.with_name(args.report.stem + "_winner.txt").write_text(str(winner) + "\n")
    if args.calibrated:
        models["Challenger + Sigmoid"] = load_model(args.calibrated, digest, cut)
    results = probability_scores(y.iloc[cut:], {name: predict(model, X.iloc[cut:])
                                               for name, model in models.items()})
    results.to_csv(args.report)
    print(results.round(5))


if __name__ == "__main__":
    main()
