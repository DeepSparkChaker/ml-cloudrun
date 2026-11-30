"""Package the tested development model (default), or optionally refit on all rows."""
from __future__ import annotations
import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.base import clone
from ml_cloudrun_demo.train_final import ROOT, load_data, sha256, versions, write_json


def train(data_path: Path, evaluated_run: Path, output_dir: Path,
          approval_id: str, scope: str = "dev") -> dict:
    if scope not in {"dev", "full"} or not approval_id.strip():
        raise ValueError("Require dev/full scope and an external review reference.")
    if output_dir.exists():
        raise FileExistsError(f"Use a new output directory: {output_dir}")
    report = json.loads((evaluated_run / "evaluation.json").read_text())
    if report["status"] != "evaluated_not_approved" or report["versions"] != versions():
        raise ValueError("Require completed evaluation and identical core library versions.")
    X, y, digest = load_data(data_path)
    if digest != report["dataset_sha256"]:
        raise ValueError("Data snapshot changed: perform a new evaluation workflow.")
    parent = evaluated_run / "final_pipeline.joblib"
    if sha256(parent) != report["artifact_sha256"]:
        raise ValueError("Evaluated artifact hash mismatch.")
    output_dir.mkdir(parents=True, exist_ok=False)
    artifact = output_dir / "production_pipeline.joblib"
    if scope == "dev":
        # Do not retrain an already tested artifact; preserve it byte for byte.
        shutil.copyfile(parent, artifact)
        train_rows = report["train_rows"]
        independent_metrics = report["test_metrics"]
    else:
        # Load trusted artifacts only. Generic clone requires a refittable estimator.
        # Custom calibration/tuning must be self-contained and leakage-safe.
        model = clone(joblib.load(parent)).fit(X[report["features"]], y)
        joblib.dump(model, artifact, compress=3)
        train_rows = len(X)
        independent_metrics = None
    manifest = {"status": "pending_release_checks", "scope": scope,
                "approval_reference": approval_id, "winner": report["winner"],
                "features": report["features"], "train_rows": train_rows,
                "dataset_sha256": digest, "parent_artifact_sha256": report["artifact_sha256"],
                "artifact_sha256": sha256(artifact), "parent_test_metrics": report["test_metrics"],
                "independent_test_metrics_for_this_artifact": independent_metrics,
                "requires_new_independent_validation": scope == "full",
                "versions": versions(), "created_utc": datetime.now(timezone.utc).isoformat()}
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/bank.csv")
    parser.add_argument("--evaluated-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--approval-id", required=True)
    parser.add_argument("--scope", choices=["dev", "full"], default="dev")
    args = parser.parse_args()
    train(args.data, args.evaluated_run, args.output_dir, args.approval_id, args.scope)


if __name__ == "__main__":
    main()
