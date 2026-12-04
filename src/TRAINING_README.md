# Minimal training and serving workflow

Extract into the repository root. Files under `src/ml_cloudrun_demo` replace matching files; no new application subfolders. The four active commands are independent. Existing data, notebooks, Docker files and artifacts are not included or modified.

## Run from the repository root

```bash
uv run --group train python -m ml_cloudrun_demo.train_baseline
uv run --group train python -m ml_cloudrun_demo.train_challenger
uv run --group train python -m ml_cloudrun_demo.compare_models
uv run --group train python -m ml_cloudrun_demo.calibrate
```

Both base pipelines fit exactly the first `int(0.85 * n)` rows, with no shuffle. No `duration` or `y` features. The last 15% is excluded from all fitting. Compare fits fresh clones on identical development CV folds and chooses a CV winner using the existing 0.001 temporal log-loss tolerance followed by stratified log loss. Test scores are reporting only, and the saved 85%-trained models are not changed.

Calibration fits fresh temporary clones on expanding development folds to generate out-of-fold predictions, then fits a logistic sigmoid on their log-odds. It wraps the existing 85%-trained Challenger; the saved underlying estimator is not refitted. This transfers a correction learned on smaller training windows to the final model, an assumption that must be validated. The earlier notebook used FrozenEstimator on a different calibration period and is not expected to produce identical results. Only the sigmoid method is implemented here. No test row is used in calibration.

To report calibrated and original predictions on the same historical test set, after the calibrator is fixed:

```bash
uv run --group train python -m ml_cloudrun_demo.compare_models \
  --calibrated artifacts/challenger_v2_sigmoid.joblib \
  --report artifacts/comparison_with_calibration.csv
```

Alternatively run calibration before the first comparison and run only the command above. The calibrated model is included in test reporting, not the two-model CV winner rule. This historical test has already been inspected in earlier experiments; a fresh unseen period is needed for independent release validation.

## Artifacts (all in existing artifacts directory)

- `baseline_v1.joblib` — 85%-trained Logistic Regression
- `challenger_v2.joblib` — 85%-trained XGBoost with TargetEncoder
- `challenger_v2_sigmoid.joblib` — same Challenger + development-only sigmoid
- One `.json` manifest per model (dataset checksum, train cutoff, artifact checksum, library versions; calibration metadata where relevant)
- `comparison.csv`, `comparison_cv.csv`, `comparison_winner.txt` — historical test, CV and CV selection, respectively

Artifacts are never silently overwritten; use `--output` for new filenames and `--baseline`, `--challenger`, `--model` to reference them. Reports may be overwritten; set a new `--report` to retain previous comparisons. Only load trusted joblib files. Use the same `uv.lock`/dependency versions for training and serving. TargetEncoder requires recent scikit-learn.

## Serve Baseline first

```bash
uv run --group train uvicorn ml_cloudrun_demo.api:app --host 0.0.0.0 --port 8080
```

For Challenger later:

```bash
MODEL_PATH=artifacts/challenger_v2_sigmoid.joblib MODEL_VERSION=challenger-v2 \
uv run --group train uvicorn ml_cloudrun_demo.api:app --host 0.0.0.0 --port 8081
```

The API preserves the 15-feature request schema and selects the features expected by the loaded artifact. Set an immutable model version in production; the default is the artifact stem. The API does not train or calibrate anything. Authentication, monitoring, container hardening, load testing and a fresh validation period are still needed before commercial production.

## Migration

The new workflow replaces the roles of the old `train_final.py` and `train_production.py`. They are deliberately not included in this patch. Keep the existing files for now because notebooks 06–08 may import their helpers or read old run-specific reports. Those notebooks are historical and are not rewritten here. After migrating them to the new `training.py`, `compare_models.py` and flat artifact filenames, retire the two legacy scripts. Existing `run_004` / `run_005` and the old 70%-trained `baseline_pipeline.joblib` remain untouched. Existing feature_config, pipeline_factory and evaluation helpers are included unchanged for compatibility. The model construction functions and named steps are retained, including the importable feature engineering functions necessary for loading earlier artifacts.

## Verification

The workflow was executed using 600 synthetic bank-like rows, scikit-learn 1.8.0 and XGBoost 3.1.3. Verified training, both CV strategies, calibration, artifact reload, API probability consistency and invalid-request handling for all three model artifacts. The actual bank.csv, repository lockfile, existing tests and trained artifacts were not supplied for this run, so real-data metrics and environment compatibility remain to be verified locally.
