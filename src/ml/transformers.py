"""Custom scikit-learn transformers."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted

from src.config import POINT_ENGINEERED_COLS


class DeviationFeatures(BaseEstimator, TransformerMixin):
    """Aggregate "distance from healthy" features computed from raw sensor values.

    Phase 01 computed these once on the whole dataset (healthy baseline taken
    from every NORMAL row, test period included). Here the baseline is *learned
    in fit()*, so inside a Pipeline / cross-validation it only ever sees the
    training rows.

    Baseline = mean / std of the sensors over training rows whose target is 0
    (healthy: not inside a failure warning window). If no labels are given,
    all rows are used.

    Output columns (same maths and order as ``config.POINT_ENGINEERED_COLS``):
        deviation_mean_abs, deviation_max_abs, n_sensors_beyond_3sd, n_zero_sensors
    """

    def __init__(self, healthy_only: bool = True):
        self.healthy_only = healthy_only

    def fit(self, X, y=None):
        X = check_array(X, dtype=np.float64)  # raises on NaN/inf: place after an imputer

        reference = X
        if self.healthy_only and y is not None:
            healthy = np.asarray(y) == 0
            if healthy.sum() >= 2:
                reference = X[healthy]

        self.mean_ = reference.mean(axis=0)
        self.std_ = reference.std(axis=0, ddof=0)
        self.n_features_in_ = X.shape[1]
        self.n_reference_rows_ = int(reference.shape[0])
        return self

    def transform(self, X):
        check_is_fitted(self, ["mean_", "std_"])
        X = check_array(X, dtype=np.float64)

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"DeviationFeatures was fitted with {self.n_features_in_} sensors, got {X.shape[1]}."
            )

        std = np.where(self.std_ > 0, self.std_, np.nan)  # constant sensor -> z = 0
        Z = np.nan_to_num((X - self.mean_) / std, nan=0.0, posinf=0.0, neginf=0.0)
        absZ = np.abs(Z)

        return np.column_stack(
            [
                absZ.mean(axis=1),
                absZ.max(axis=1),
                (absZ > 3).sum(axis=1),
                (X == 0).sum(axis=1),
            ]
        )

    def get_feature_names_out(self, input_features=None):
        return np.asarray(POINT_ENGINEERED_COLS, dtype=object)
