"""Fit a sigmoid on chronological out-of-fold development scores only."""
import argparse
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from ml_cloudrun_demo.calibration_utils import SigmoidPipeline
from ml_cloudrun_demo.training import ARTIFACTS, DATA, load_data, load_model, predict, save_model


def calibrate(model, X_dev, y_dev):
    # Each calibration prediction comes from a model trained on earlier rows.
    probabilities, labels = [], []
    for tr, va in TimeSeriesSplit(5).split(X_dev):
        if y_dev.iloc[tr].nunique() != 2 or y_dev.iloc[va].nunique() != 2:
            raise ValueError("Calibration fold lacks a target class")
        fold = clone(model).fit(X_dev.iloc[tr][list(model.feature_names_in_)], y_dev.iloc[tr])
        probabilities.extend(predict(fold, X_dev.iloc[va]))
        labels.extend(y_dev.iloc[va])
    sigmoid = LogisticRegression().fit(SigmoidPipeline.scores(probabilities), labels)
    # The original 85%-trained model is preserved, not refitted.
    return SigmoidPipeline(model, sigmoid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--model", default=ARTIFACTS / "challenger_v2.joblib")
    parser.add_argument("--output", default=ARTIFACTS / "challenger_v2_sigmoid.joblib")
    args = parser.parse_args()
    X, y, cut, digest = load_data(args.data)
    model = load_model(args.model, digest, cut)
    calibrated = calibrate(model, X.iloc[:cut], y.iloc[:cut])
    save_model(calibrated, args.output, digest, cut, calibration="temporal_oof_sigmoid",
               parent=str(args.model))


if __name__ == "__main__":
    main()
