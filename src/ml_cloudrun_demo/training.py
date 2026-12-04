"""One data split and one artifact format for every model."""
import hashlib
import json
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/raw/bank.csv"
ARTIFACTS = ROOT / "artifacts"


def load_data(path=DATA):
    raw = Path(path).read_bytes()
    data = pd.read_csv(BytesIO(raw), sep=";")
    if not data["y"].isin(["yes", "no"]).all():
        raise ValueError("Invalid target labels")
    X = data.drop(columns=["y", "duration"], errors="ignore")
    y = data["y"].eq("yes").astype(int)
    cut = int(0.85 * len(data))
    if not 0 < cut < len(data):
        raise ValueError("Empty development or test split")
    return X, y, cut, hashlib.sha256(raw).hexdigest()


def predict(model, X):
    p = model.predict_proba(X[list(model.feature_names_in_)])[:, list(model.classes_).index(1)]
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid probabilities")
    return p


def versions():
    return {"sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
            "pandas": pd.__version__, "numpy": np.__version__, "joblib": joblib.__version__}


def save_model(model, path, digest, cut, **metadata):
    path = Path(path)
    sidecar = path.with_suffix(".json")
    if path.exists() or sidecar.exists():
        raise FileExistsError(f"Choose a new artifact name: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)
    report = dict(dataset_sha256=digest, train_rows=cut, versions=versions(),
                  artifact_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **metadata)
    sidecar.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {path}")


def load_model(path, digest, cut):
    path = Path(path)
    report = json.loads(path.with_suffix(".json").read_text())
    if (report["dataset_sha256"], report["train_rows"], report["versions"]) != (digest, cut, versions()):
        raise ValueError("Artifact does not match data split or library versions")
    if report["artifact_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("Artifact hash mismatch")
    return joblib.load(path)  # Only load trusted local artifacts.


def train_model(spec, path, data_path=DATA):
    X, y, cut, digest = load_data(data_path)
    model = spec.estimator.fit(X.iloc[:cut][list(spec.columns)], y.iloc[:cut])
    save_model(model, path, digest, cut)
    return model
