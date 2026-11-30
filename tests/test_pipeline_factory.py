"""Fast test with no external dataset or cloud credentials."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from ml_cloudrun_demo.feature_config import baseline_blocks
from ml_cloudrun_demo.pipeline_factory import PipelineFactory


def test_factory_predicts_with_unknown_categories_and_missing_age():
    X = pd.DataFrame({
        "age": [20, 32, 45, 54, 29, None, 48, 36],
        "job": ["admin.", "student", "technician", "admin."] * 2,
        "marital": ["single", "married"] * 4,
        "education": ["university.degree", "high.school"] * 4,
        "default": ["no", "unknown"] * 4,
        "housing": ["yes", "no"] * 4,
        "loan": ["no", "yes"] * 4,
    })
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])

    pipe = PipelineFactory.build(
        baseline_blocks(), LogisticRegression(solver="liblinear")
    )
    pipe.fit(X, y)

    new = X.iloc[[0]].copy()
    new["job"] = "new_unseen_job"
    probabilities = pipe.predict_proba(new)
    assert probabilities.shape == (1, 2)
    assert np.isfinite(probabilities).all()
    assert np.isclose(probabilities.sum(), 1)


def test_factory_rejects_duplicate_columns():
    from ml_cloudrun_demo.feature_config import numeric_pipeline

    with pytest.raises(ValueError, match="multiple blocks"):
        PipelineFactory.build({
            "age_a": (["age"], numeric_pipeline()),
            "age_b": (["age"], numeric_pipeline()),
        }, LogisticRegression())
