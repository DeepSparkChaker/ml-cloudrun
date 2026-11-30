"""Reusable binary-classifier evaluation. Inputs: true labels and P(Y=1)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    log_loss, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit


def probability_metrics(y, probability):
    """Threshold-free metrics; Brier and log loss are smaller-is-better."""
    y, p = np.asarray(y), np.asarray(probability)
    out = {"n": len(y), "subscription_rate": y.mean(),
           "PR_AUC_AP": average_precision_score(y, p),
           "ROC_AUC": roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
           "Brier": brier_score_loss(y, p),
           "Log_loss": log_loss(y, p, labels=[0, 1])}
    return pd.Series(out, name="value")


def threshold_table(y, probability, thresholds=np.arange(.05, .51, .05)):
    """Selection metrics at user-specified thresholds, not refitted models."""
    y, p = np.asarray(y), np.asarray(probability)
    rows = []
    for t in thresholds:
        predicted = p >= t
        tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
        rows.append({"threshold": float(t), "flagged": int(predicted.sum()),
                     "precision": precision_score(y, predicted, zero_division=0),
                     "recall": recall_score(y, predicted, zero_division=0),
                     "f1": f1_score(y, predicted, zero_division=0),
                     "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)})
    return pd.DataFrame(rows)


def plot_evaluation(y, probability, bins=10):
    """Three compact diagnostic charts, no model fitting or calibration tuning."""
    y, p = np.asarray(y), np.asarray(probability)
    table = threshold_table(y, p, thresholds=np.linspace(.02, .8, 40))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].plot(table.threshold, table.precision, label="Precision")
    axes[0].plot(table.threshold, table.recall, label="Recall")
    axes[0].set(xlabel="Decision threshold", ylabel="Metric", title="Threshold trade-off")
    axes[0].legend()
    if len(np.unique(y)) == 2:
        observed, predicted = calibration_curve(y, p, n_bins=bins, strategy="quantile")
        axes[1].plot(predicted, observed, "o-", label="Model")
    axes[1].plot([0, 1], [0, 1], "--", label="Perfect calibration")
    axes[1].set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted probability",
                ylabel="Observed subscription rate", title="Calibration")
    axes[1].legend()
    axes[2].hist(p[y == 0], bins=25, alpha=.65, label="No subscription")
    axes[2].hist(p[y == 1], bins=25, alpha=.65, label="Subscribed")
    axes[2].set(xlabel="Predicted probability", ylabel="Customers", title="Probability distribution")
    axes[2].legend()
    fig.tight_layout()
    return fig


def expanding_cv(estimator, X_train, y_train, n_splits=3):
    """Fit complete pipeline on past rows, score on later rows; single CPU job."""
    folds = TimeSeriesSplit(n_splits=n_splits)
    rows = []
    for fold, (tr, va) in enumerate(folds.split(X_train), start=1):
        model = clone(estimator).fit(X_train.iloc[tr], y_train.iloc[tr])
        p = model.predict_proba(X_train.iloc[va])[:, 1]
        scores = probability_metrics(y_train.iloc[va], p)
        rows.append({"fold": fold, "train_n": len(tr), "valid_n": len(va),
                     **scores.to_dict()})
    return pd.DataFrame(rows).set_index("fold")
