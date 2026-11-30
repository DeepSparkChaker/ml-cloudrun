# Step 1 — Modular banking ML pipeline

Copy the `src/` and `tests/` directories from this archive into the **root** of
`~/projects/ml_cloudrun_demo/`. Existing notebooks and source files stay intact.

## Run (WSL, from repository root)

```bash
cd ~/projects/ml_cloudrun_demo
uv sync --group train --group dev
PYTHONPATH=src uv run --group dev pytest -q tests/test_pipeline_factory.py
PYTHONPATH=src uv run --group train python -m ml_cloudrun_demo.train_baseline
```

The training command expects `data/raw/bank.csv`, specifically the UCI
**bank-additional-full** 41,188-row schema (which has `day_of_week` and
`euribor3m`). It uses only these **seven pre-campaign baseline features**:
`age`, `job`, `marital`, `education`, `default`, `housing`, `loan`.

It holds out the **last 15%** for future testing, prints validation AP and
ROC-AUC, and saves the **whole fitted pipeline** to
`artifacts/baseline_pipeline.joblib`.

> Do not commit generated `.joblib` files or raw banking data to Git.
> Only load joblib artifacts from trusted sources; loading can execute code.
> This is a baseline engineering demonstration, not yet a production-validated model.

## Change one feature's preprocessing

```python
from ml_cloudrun_demo.feature_config import baseline_blocks, numeric_pipeline
from ml_cloudrun_demo.pipeline_factory import PipelineFactory
from sklearn.linear_model import LogisticRegression

blocks = baseline_blocks()
blocks["age"] = (["age"], numeric_pipeline())  # swap with your custom estimator
pipe = PipelineFactory.build(blocks, LogisticRegression(solver="liblinear"))
```

A feature block accepts any scikit-learn compatible transformer / Pipeline.
The factory **only assembles** blocks, ensuring the same fitted transformations
are used in training and inference. Numerical and categorical transformers use
single CPU operation by default; OneHotEncoder emits sparse features.

## Next step (not included)

Add a separate experiment config with advanced feature engineering and tuned
preprocessing, measure improvements on the same chronological validation set,
then evaluate once on the final untouched test set.
