"""Probability calibration diagnostics and illustrative bank threshold economics.

Reconstructed for 04_model_calibration.ipynb. Functions evaluate supplied
predictions only; they never fit a model or calibrator.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, brier_score_loss, log_loss, roc_auc_score,
)


def _labels(y):
    y = np.asarray(y)
    if y.ndim != 1 or not len(y) or not np.isin(y, [0, 1]).all():
        raise ValueError("y must be a non-empty 1D array of binary labels (0/1).")
    return y.astype(int)


def _probabilities(p, n):
    p = np.asarray(p, dtype=float)
    if p.shape != (n,) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Predictions must be a finite 1D array in [0, 1], matching y.")
    return p


def probability_scores(y, predictions):
    """One row per model; lower Brier/LogLoss, higher ROC_AUC/PR_AUC_AP."""
    y = _labels(y)
    rows = []
    for name, probability in predictions.items():
        p = _probabilities(probability, len(y))
        rows.append({
            "method": name,
            "Brier": brier_score_loss(y, p),
            "LogLoss": log_loss(y, p, labels=[0, 1]),
            "ROC_AUC": roc_auc_score(y, p) if np.unique(y).size == 2 else np.nan,
            "PR_AUC_AP": average_precision_score(y, p) if y.any() else 0.0,
            "Mean_predicted_CVR": p.mean(),
            "Actual_CVR": y.mean(),
        })
    return pd.DataFrame(rows).set_index("method")


def calibration_rows(y, predictions, n_bins=10):
    """Fixed, roughly equal-size bands sorted by Original predicted probability.

    All models share exactly the same customers in each band. Ties are broken
    by original row order (stable sort). Probabilities remain on the 0–1 scale.
    """
    y = _labels(y)
    if "Original" not in predictions:
        raise ValueError("predictions must contain an 'Original' entry.")
    if not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer.")
    probs = {name: _probabilities(p, len(y)) for name, p in predictions.items()}
    order = np.argsort(probs["Original"], kind="stable")
    rows = []
    for band, idx in enumerate(np.array_split(order, min(n_bins, len(y))), start=1):
        rows.append({
            "band": band,
            "customers": len(idx),
            "subscribers": int(y[idx].sum()),
            "actual_CVR": y[idx].mean(),
            **{f"{name}_pred": p[idx].mean() for name, p in probs.items()},
        })
    return pd.DataFrame(rows).set_index("band")


def threshold_economics(y, probability, thresholds, value, cost):
    """Evaluate p >= threshold using observed responses and predicted value.

    Scores are response-based, not causal incremental profits. At threshold
    1.0, exact probabilities of 1.0 are still flagged; use a threshold above
    1.0 if an unconditional no-contact policy is needed.
    """
    y = _labels(y)
    p = _probabilities(probability, len(y))
    value, cost = float(value), float(cost)
    if not np.isfinite([value, cost]).all() or min(value, cost) < 0:
        raise ValueError("value and cost must be finite and nonnegative.")
    positives = int(y.sum())
    rows = []
    for threshold in thresholds:
        t = float(threshold)
        if not np.isfinite(t):
            raise ValueError("Thresholds must be finite.")
        flagged = p >= t
        n = int(flagged.sum())
        tp = int(y[flagged].sum())
        fp = n - tp
        expected = float(p[flagged].sum())
        rows.append({
            "threshold": t,
            "flagged": n,
            "TP": tp,
            "FP": fp,
            "FN": positives - tp,
            "TN": len(y) - positives - fp,
            "precision": tp / n if n else 0.0,
            "recall": tp / positives if positives else 0.0,
            "expected_subscriptions": expected,
            "observed_score_EUR": tp * value - n * cost,
            "forecast_score_EUR": expected * value - n * cost,
        })
    return pd.DataFrame(rows)


class SigmoidPipeline:
    """A fitted base pipeline followed by a sigmoid of its raw log-odds."""

    def __init__(self, model, calibrator):
        self.model = model
        self.calibrator = calibrator
        self.feature_names_in_ = model.feature_names_in_
        self.classes_ = model.classes_

    @staticmethod
    def scores(probabilities):
        p = np.clip(np.asarray(probabilities, dtype=float), 1e-7, 1 - 1e-7)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def predict_proba(self, X):
        p = self.model.predict_proba(X)[:, 1]
        return self.calibrator.predict_proba(self.scores(p))
