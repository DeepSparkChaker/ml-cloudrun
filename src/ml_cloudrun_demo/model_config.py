"""Two independent candidate pipelines with grouped preprocessing blocks."""
from dataclasses import dataclass

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, TargetEncoder
from xgboost import XGBClassifier

from ml_cloudrun_demo.feature_config import numeric_pipeline, categorical_pipeline
from ml_cloudrun_demo.pipeline_factory import PipelineFactory

SEED = 42


@dataclass(frozen=True)
class Candidate:
    estimator: BaseEstimator
    columns: tuple[str, ...]


def candidate(blocks, model):
    columns = tuple(col for cols, _ in blocks.values() for col in cols)
    return Candidate(PipelineFactory.build(blocks, model), columns)


def target_pipeline():
    # Missing values are categories in TargetEncoder; no imputation required.
    # Internal cross-fitting uses only the current outer training fold.
    return TargetEncoder(target_type="binary", smooth="auto", cv=5,
                         shuffle=True, random_state=SEED)


def loan_profile(X):
    housing = X["housing"].fillna("missing").astype(str)
    loan = X["loan"].fillna("missing").astype(str)
    return pd.DataFrame({"loan_profile": housing + "|" + loan}, index=X.index)


def loan_profile_names(transformer, input_features):
    return ["loan_profile"]


def build_baseline():
    # 1. Baseline: same seven inputs and transformations, grouped by type.
    baseline_blocks = {
        "numeric": (["age"], numeric_pipeline()),
        "categorical": (["job", "marital", "education", "default", "housing", "loan"],
                        categorical_pipeline()),
    }
    return candidate(baseline_blocks, LogisticRegression(
        solver="liblinear", max_iter=500, random_state=SEED))



def build_challenger():
    # 2. Challenger: 15 raw inputs plus engineered features.
    challenger_blocks = {
        "numeric": (["previous", "emp.var.rate", "cons.price.idx",
                     "cons.conf.idx", "euribor3m", "nr.employed"], numeric_pipeline()),
        # pdays is deliberately categorical, including the 999 sentinel.
        "categorical": (["job", "marital", "education", "default", "pdays", "poutcome"],
                        target_pipeline()),
        "age": (["age"], make_union(
            numeric_pipeline(),
            make_pipeline(SimpleImputer(strategy="median"),
                          KBinsDiscretizer(n_bins=5, encode="onehot", strategy="uniform")),
        )),
        "loans": (["housing", "loan"], make_union(
            target_pipeline(),
            make_pipeline(FunctionTransformer(loan_profile, feature_names_out=loan_profile_names),
                          target_pipeline()),
        )),
    }
    challenger = candidate(challenger_blocks, XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, objective="binary:logistic", eval_metric="logloss",
        tree_method="hist", random_state=SEED, n_jobs=1))
    challenger.estimator.set_params(features__sparse_threshold=0.0)

    return challenger


def build_candidates():
    return {"Baseline": build_baseline(), "Challenger": build_challenger()}
