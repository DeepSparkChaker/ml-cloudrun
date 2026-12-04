"""Train Logistic Regression on the first 85% only."""
import argparse
from ml_cloudrun_demo.model_config import build_baseline
from ml_cloudrun_demo.training import ARTIFACTS, DATA, train_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--output", default=ARTIFACTS / "baseline_v1.joblib")
    args = parser.parse_args()
    train_model(build_baseline(), args.output, args.data)


if __name__ == "__main__":
    main()
