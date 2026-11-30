# Baseline evaluation (step 2)

Unzip into the existing repository root. Files added:

- `src/ml_cloudrun_demo/evaluation.py`: generic metrics, threshold table, plots, expanding-fold CV
- `notebooks/03_baseline_evaluation.ipynb`: baseline-only teaching notebook
- `tests/test_evaluation.py`: quick function test

Commands from repository root:

```bash
PYTHONPATH=src uv run --group train python -m ml_cloudrun_demo.train_baseline
PYTHONPATH=src uv run --group dev pytest -q tests/test_evaluation.py
uv run --group train jupyter lab
```

No existing files overwritten. Uses the first 70% train, next 15% validation, final 15% reserved test. CSV must be date-ordered UCI bank-additional dataset at `data/raw/bank.csv`.

Requires scikit-learn, matplotlib, pandas, numpy, joblib, JupyterLab; those should be in your existing environment.
