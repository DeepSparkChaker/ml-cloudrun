"""Assemble user-supplied feature transformers and a classifier into one pipeline."""

from collections.abc import Mapping, Sequence

from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


class PipelineFactory:
    """Does not choose features, transformations, or models: only assembles them."""

    @staticmethod
    def build(
        feature_blocks: Mapping[str, tuple[Sequence[str], BaseEstimator]],
        model: BaseEstimator,
    ) -> Pipeline:
        if not feature_blocks:
            raise ValueError("At least one feature block is required.")

        transformers = []
        used_columns: set[str] = set()
        for name, (columns, transformer) in feature_blocks.items():
            selected = list(columns)
            if not selected:
                raise ValueError(f"Feature block {name!r} has no columns.")
            repeated = used_columns.intersection(selected)
            if repeated:
                raise ValueError(f"Columns assigned to multiple blocks: {sorted(repeated)}")
            used_columns.update(selected)
            transformers.append((name, clone(transformer), selected))

        return Pipeline([
            ("features", ColumnTransformer(
                transformers=transformers,
                remainder="drop",
                sparse_threshold=1.0,
                n_jobs=1,
            )),
            ("model", clone(model)),
        ])
