import numpy as np
from ml_cloudrun_demo.evaluation import probability_metrics, threshold_table


def test_metric_and_threshold_counts():
    y = np.array([0, 1, 0, 1])
    p = np.array([.1, .9, .4, .6])
    assert probability_metrics(y, p)["Brier"] > 0
    row = threshold_table(y, p, [.5]).iloc[0]
    assert (row.TP, row.FP, row.FN, row.TN) == (2, 0, 0, 2)
