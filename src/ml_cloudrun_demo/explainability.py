"""Local SHAP in raw log-odds; no training data required at serving time."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import shap
from scipy.special import expit
from scipy.sparse import issparse
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ml_cloudrun_demo.calibration_utils import SigmoidPipeline


def dense(z):
    return z.toarray() if issparse(z) else np.asarray(z)


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_reference(model_path, data_path):
    """Export only the training mean, bound to the exact saved baseline."""
    from ml_cloudrun_demo.training import load_data, load_model

    X, _, cut, digest = load_data(data_path)
    model = load_model(model_path, digest, cut)
    if not isinstance(model, Pipeline) or not isinstance(model['model'], LogisticRegression):
        raise ValueError('Reference export expects the uncalibrated baseline pipeline')
    prep = model['features']
    Z = prep.transform(X.iloc[:cut][list(model.feature_names_in_)])
    reference = dict(artifact_sha256=fingerprint(model_path),
                     features=prep.get_feature_names_out().tolist(),
                     mean=np.asarray(Z.mean(axis=0)).ravel().tolist())
    path = Path(model_path).with_suffix('.reference.json')
    path.write_text(json.dumps(reference, indent=2, allow_nan=False) + '\n')
    return path


class Explainer:
    def __init__(self, model, model_path):
        self.pipeline = model.model if isinstance(model, SigmoidPipeline) else model
        if not isinstance(self.pipeline, Pipeline):
            raise TypeError('Expected a fitted pipeline or SigmoidPipeline')
        self.prep, clf = self.pipeline['features'], self.pipeline['model']
        self.names = self.prep.get_feature_names_out().tolist()
        if isinstance(clf, LogisticRegression):
            ref = json.loads(Path(model_path).with_suffix('.reference.json').read_text())
            if ref['artifact_sha256'] != fingerprint(model_path) or ref['features'] != self.names:
                raise ValueError('SHAP reference does not match model artifact')
            mean = np.asarray(ref['mean'], dtype=float).reshape(1, -1)
            if mean.shape[1] != len(self.names) or not np.isfinite(mean).all():
                raise ValueError('Invalid SHAP reference')
            self.explainer = shap.LinearExplainer(clf, mean)
        elif isinstance(clf, XGBClassifier):
            if self.prep.sparse_threshold != 0:
                raise ValueError('Expected dense XGBoost preprocessing')
            self.explainer = shap.TreeExplainer(clf, model_output='raw')
        else:
            raise TypeError('Unsupported classifier')

    def explain(self, X):
        Z = dense(self.prep.transform(X))
        result = self.explainer(Z)[0]
        base = float(result.base_values)
        values = np.asarray(result.values, dtype=float)
        raw_cvr = float(self.pipeline.predict_proba(X)[0, 1])
        if not np.isclose(expit(base + values.sum()), raw_cvr, atol=2e-5, rtol=2e-5):
            raise ValueError('SHAP does not reconstruct the raw prediction')
        effects = dict(zip(self.names, values.tolist(), strict=True))
        ranked = sorted(effects, key=lambda k: abs(effects[k]), reverse=True)
        positive = next((k for k in ranked if effects[k] > 1e-8), None)
        negative = next((k for k in ranked if effects[k] < -1e-8), None)
        parts = []
        if positive:
            parts.append(f'{positive} has the largest positive contribution')
        if negative:
            parts.append(f'{negative} has the largest negative contribution')
        return dict(base_value=base, reference_cvr=float(expit(base)), raw_cvr=raw_cvr,
                    unit='log_odds', shap_values=effects,
                    summary='; '.join(parts) + '.' if parts else 'No material feature contributions.')


if __name__ == '__main__':
    from ml_cloudrun_demo.training import ARTIFACTS, DATA

    parser = argparse.ArgumentParser(description='Export baseline SHAP reference')
    parser.add_argument('--model', type=Path, default=ARTIFACTS / 'baseline_v1.joblib')
    parser.add_argument('--data', type=Path, default=DATA)
    args = parser.parse_args()
    print(make_reference(args.model, args.data))
