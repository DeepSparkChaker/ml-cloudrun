"""Compare fixed candidates on development data; lock winner before final test."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             log_loss, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit
from ml_cloudrun_demo.model_config import Candidate, SEED, build_candidates

ROOT = Path(__file__).resolve().parents[2]
LOG = logging.getLogger(__name__)
SELECTION_CRITERION = "temporal_log_loss_tolerance_then_stratified_log_loss"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def versions() -> dict:
    return {"python": platform.python_version(), "sklearn": sklearn.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__}


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series, str]:
    raw = path.read_bytes()
    data = pd.read_csv(BytesIO(raw), sep=";")
    if "y" not in data or not data["y"].isin(["yes", "no"]).all():
        raise ValueError("Expected target y containing only yes/no.")
    if len(data) != 41_188:
        LOG.warning("Not the expected UCI full row count; verify data provenance/order.")
    # Never make target or post-call duration available to candidates.
    X = data.drop(columns=["y", "duration"], errors="ignore")
    return X, data["y"].eq("yes").astype(int), hashlib.sha256(raw).hexdigest()


def validate_candidates(candidates: dict[str, Candidate], X: pd.DataFrame) -> None:
    if not candidates:
        raise ValueError("At least one candidate required.")
    for name, spec in candidates.items():
        if not spec.columns or len(set(spec.columns)) != len(spec.columns):
            raise ValueError(f"{name}: expected unique, nonempty input columns.")
        if missing := set(spec.columns) - set(X.columns):
            raise ValueError(f"{name}: missing or forbidden inputs: {sorted(missing)}")
        clone(spec.estimator)  # fail early for non-cloneable estimators


def predict(model, X: pd.DataFrame) -> np.ndarray:
    classes = np.asarray(model.classes_)
    if set(classes) != {0, 1}:
        raise ValueError("Expected binary classifier with classes 0 and 1.")
    p = np.asarray(model.predict_proba(X))[:, int(np.flatnonzero(classes == 1)[0])]
    if p.shape != (len(X),) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid probability predictions.")
    return p


def metrics(y: pd.Series, p: np.ndarray, prior: float) -> dict:
    ref = np.full(len(y), prior)
    bs = float(brier_score_loss(y, p))
    ref_bs = float(brier_score_loss(y, ref))
    both = y.nunique() == 2
    return {"log_loss": float(log_loss(y, p, labels=[0, 1])), "brier": bs,
            "roc_auc": float(roc_auc_score(y, p)) if both else None,
            "average_precision": float(average_precision_score(y, p)) if both else None,
            "actual_cvr": float(y.mean()), "predicted_cvr": float(p.mean()),
            "baseline_log_loss": float(log_loss(y, ref, labels=[0, 1])),
            "baseline_brier": ref_bs, "brier_skill": 1 - bs / ref_bs if ref_bs else None}


def compare(candidates, X_dev, y_dev, n_splits=5, gap=0):
    """All candidates share indices; each fold fits a fresh complete pipeline."""
    validate_candidates(candidates, X_dev)
    splitters = {
        "time_series": TimeSeriesSplit(n_splits=n_splits, gap=gap),
        "stratified": StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED),
    }
    rows = []
    for strategy, splitter in splitters.items():
        folds = list(splitter.split(X_dev, y_dev))
        for fold, (tr, va) in enumerate(folds, 1):
            yt, yv = y_dev.iloc[tr], y_dev.iloc[va]
            if yt.nunique() != 2 or yv.nunique() != 2:
                raise ValueError(f"{strategy} fold {fold} lacks a target class; revise windows.")
            for name, spec in candidates.items():
                cols = list(spec.columns)
                model = clone(spec.estimator).fit(X_dev.iloc[tr][cols], yt)
                p = predict(model, X_dev.iloc[va][cols])
                rows.append({"strategy": strategy, "model": name, "fold": fold,
                             "train_n": len(tr), "valid_n": len(va),
                             **metrics(yv, p, float(yt.mean()))})
    detail = pd.DataFrame(rows)
    summary = detail.groupby(["strategy", "model"], sort=False).agg(
        log_loss=("log_loss", "mean"), log_loss_std=("log_loss", "std"),
        brier=("brier", "mean"), roc_auc=("roc_auc", "mean"),
        average_precision=("average_precision", "mean"),
        baseline_log_loss=("baseline_log_loss", "mean"),
        brier_skill=("brier_skill", "mean"))
    return detail, summary


def select_winner(summary, tolerance=0.001):
    """Keep temporally competitive candidates; rank by stratified Log Loss."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be finite and nonnegative.")
    temporal = summary.loc["time_series"]
    stratified = summary.loc["stratified"]
    if set(temporal.index) != set(stratified.index):
        raise ValueError("Both CV strategies must contain the same candidates.")
    if not np.isfinite(temporal[["log_loss", "brier"]]).all().all() or not np.isfinite(stratified["log_loss"]).all():
        raise ValueError("Selection scores must be finite.")
    eligible = temporal.loc[temporal.log_loss <= temporal.log_loss.min() + tolerance].copy()
    eligible["stratified_loss"] = stratified["log_loss"]
    ranked = eligible.sort_values(["stratified_loss", "brier", "log_loss"], kind="stable")
    return str(ranked.index[0])


def train(data_path: Path, run_dir: Path, n_splits=5, gap=0,
          test_all=False, candidates=None, tolerance=0.001) -> dict:
    if run_dir.exists():
        raise FileExistsError(f"Use a new run directory: {run_dir}")
    X, y, digest = load_data(data_path)
    cut = int(.85 * len(X))
    end = cut - gap  # optional embargo before final test as well
    if gap < 0 or n_splits < 2 or end <= n_splits or cut >= len(X):
        raise ValueError("Invalid split or gap.")
    X_dev, y_dev = X.iloc[:end], y.iloc[:end]
    candidates = build_candidates() if candidates is None else candidates
    detail, summary = compare(candidates, X_dev, y_dev, n_splits, gap)
    # Lock winner using development CV only, before inspecting test.
    winner = select_winner(summary, tolerance)
    run_dir.mkdir(parents=True, exist_ok=False)
    detail.to_csv(run_dir / "cv_folds.csv", index=False)
    summary.to_csv(run_dir / "cv_summary.csv")
    write_json(run_dir / "selection.json", {"winner": winner,
               "criterion": SELECTION_CRITERION, "selection_tolerance": tolerance, "test_all": test_all,
               "dataset_sha256": digest, "train_rows": end, "test_start": cut})
    LOG.info("Locked winner before test: %s", winner)
    # Fit every predeclared test candidate on the same development rows.
    X_test, y_test = X.iloc[cut:], y.iloc[cut:]
    if y_test.nunique() != 2:
        raise ValueError("Test lacks a target class.")
    test_results = {}
    for name in (list(candidates) if test_all else [winner]):
        spec = candidates[name]
        cols = list(spec.columns)
        fitted = clone(spec.estimator).fit(X_dev[cols], y_dev)
        test_results[name] = metrics(y_test, predict(fitted, X_test[cols]), float(y_dev.mean()))
        if name == winner:
            joblib.dump(fitted, run_dir / "final_pipeline.joblib", compress=3)
    pd.DataFrame.from_dict(test_results, orient="index").rename_axis("model").to_csv(run_dir / "test_metrics.csv")
    report = {"status": "evaluated_not_approved", "winner": winner,
              "selection_metric": SELECTION_CRITERION, "selection_tolerance": tolerance, "test_all": test_all,
              "dataset_sha256": digest, "dataset_rows": len(X), "train_rows": end,
              "test_start": cut, "test_rows": len(X_test), "gap_rows": gap,
              "n_splits": n_splits, "seed": SEED, "features": list(candidates[winner].columns),
              "test_metrics": test_results[winner], "all_test_metrics": test_results,
              "artifact_sha256": sha256(run_dir / "final_pipeline.joblib"),
              "versions": versions(), "created_utc": datetime.now(timezone.utc).isoformat()}
    write_json(run_dir / "evaluation.json", report)
    LOG.info("CV:\n%s\nTest:\n%s", summary.round(5), pd.DataFrame(test_results).T.round(5))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/bank.csv")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--gap", type=int, default=0, help="Embargo in rows, not days")
    parser.add_argument("--tolerance", type=float, default=0.001, help="Absolute temporal Log Loss tolerance")
    parser.add_argument("--test-all", action="store_true", help="Report all fixed candidates; never reselect on test")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    train(args.data, args.run_dir, args.n_splits, args.gap, args.test_all, tolerance=args.tolerance)


if __name__ == "__main__":
    main()
