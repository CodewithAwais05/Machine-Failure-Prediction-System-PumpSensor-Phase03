"""Build the preprocessing ColumnTransformer and the full sklearn Pipeline.

Structure (every learned step is fitted inside the Pipeline, so cross-validation
never leaks validation rows into the preprocessing):

    Pipeline
     |- preprocess : ColumnTransformer
     |     |- num : SimpleImputer(median)  -> StandardScaler            (numeric columns)
     |     |- dev : SimpleImputer(median)  -> DeviationFeatures
     |     |        -> StandardScaler                                  (sensor columns)
     |     '- cat : SimpleImputer(most_frequent) -> OneHotEncoder      (only if categorical columns exist)
     '- classifier : any estimator from src.ml.models
"""

from typing import Optional

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.ml.data import FeatureSpec
from src.ml.transformers import DeviationFeatures


def build_preprocessor(spec: FeatureSpec, use_deviation_features: bool = True) -> ColumnTransformer:
    """ColumnTransformer with separate numeric / deviation / categorical branches."""
    transformers = []

    if spec.numeric:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        # keep_empty_features: an all-NaN column must not silently vanish
                        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                list(spec.numeric),
            )
        )

    if use_deviation_features and spec.sensors:
        transformers.append(
            (
                "dev",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("deviation", DeviationFeatures()),
                        ("scale", StandardScaler()),
                    ]
                ),
                list(spec.sensors),
            )
        )

    if spec.categorical:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                list(spec.categorical),
            )
        )

    if not transformers:
        raise ValueError("No feature branches could be built (no numeric, sensor or categorical columns).")

    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)


def build_pipeline(
    classifier: BaseEstimator,
    spec: FeatureSpec,
    use_deviation_features: bool = True,
    preprocessor: Optional[ColumnTransformer] = None,
) -> Pipeline:
    """Full preprocessing + classifier Pipeline (one object -> one artifact)."""
    pre = preprocessor if preprocessor is not None else build_preprocessor(spec, use_deviation_features)
    return Pipeline([("preprocess", pre), ("classifier", classifier)])
