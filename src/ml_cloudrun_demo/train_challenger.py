"""Train XGBoost on the first 85% only."""
import argparse
from ml_cloudrun_demo.model_config import build_challenger
from ml_cloudrun_demo.training import ARTIFACTS, DATA, train_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--output", default=ARTIFACTS / "challenger_v2.joblib")
    args = parser.parse_args()
    train_model(build_challenger(), args.output, args.data)


if __name__ == "__main__":
    main()
