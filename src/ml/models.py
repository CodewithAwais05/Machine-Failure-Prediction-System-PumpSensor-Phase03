"""Classifier definitions and hyper-parameter search spaces.

Class imbalance (failures are a few percent of rows) is handled inside every
estimator with balanced class weights, so the same data split is used for all
models and no resampling can leak into validation folds.

Parameter names use the ``classifier__`` prefix because the estimator is the
last step of the Pipeline built in pipelines.py.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List

from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight


class BalancedGradientBoostingClassifier(GradientBoostingClassifier):
    """GradientBoostingClassifier with automatic class balancing.

    sklearn's GradientBoostingClassifier has no ``class_weight`` argument. This
    subclass computes balanced sample weights from the labels it is given in
    ``fit`` - i.e. from each cross-validation TRAIN fold only - unless the
    caller passes explicit weights.
    """

    def fit(self, X, y, sample_weight=None, monitor=None):
        if sample_weight is None:
            sample_weight = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=sample_weight, monitor=monitor)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    factory: Callable[[int], BaseEstimator]  # random_state -> fresh estimator
    param_space: Dict[str, list]
    search: str  # "grid" (exhaustive) or "random" (sampled, n_iter candidates)
    rationale: str


def _logistic(seed: int) -> BaseEstimator:
    return LogisticRegression(class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=seed)


def _tree(seed: int) -> BaseEstimator:
    return DecisionTreeClassifier(class_weight="balanced", random_state=seed)


def _forest(seed: int) -> BaseEstimator:
    # n_jobs=1: parallelism is spent on the search folds, not inside each forest
    return RandomForestClassifier(class_weight="balanced", n_jobs=1, random_state=seed)


def _gboost(seed: int) -> BaseEstimator:
    return BalancedGradientBoostingClassifier(random_state=seed)


def _hist_gboost(seed: int) -> BaseEstimator:
    # early_stopping=False: sklearn's internal validation split is random, which
    # would leak neighbouring minutes of the same failure into its validation set
    return HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False, random_state=seed)


def _dummy(seed: int) -> BaseEstimator:
    return DummyClassifier(strategy="prior")


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "logistic_regression": ModelSpec(
        key="logistic_regression",
        label="Logistic Regression",
        factory=_logistic,
        param_space={"classifier__C": [0.001, 0.01, 0.1, 1.0, 10.0]},
        search="grid",
        rationale="Linear, interpretable baseline; strength of L2 regularisation is the only knob that matters.",
    ),
    "decision_tree": ModelSpec(
        key="decision_tree",
        label="Decision Tree",
        factory=_tree,
        param_space={
            "classifier__max_depth": [3, 5, 8, 12],
            "classifier__min_samples_leaf": [20, 100, 500],
        },
        search="grid",
        rationale="Small space (12 candidates), searched exhaustively; leaf size guards against memorising single episodes.",
    ),
    "random_forest": ModelSpec(
        key="random_forest",
        label="Random Forest",
        factory=_forest,
        param_space={
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [8, 12, 16],
            "classifier__min_samples_leaf": [5, 20, 50],
            "classifier__max_features": ["sqrt", 0.3],
            "classifier__class_weight": ["balanced", "balanced_subsample"],
        },
        search="random",
        rationale="Large space (108 candidates); n_iter random draws keep the cost bounded on a laptop.",
    ),
    "gradient_boosting": ModelSpec(
        key="gradient_boosting",
        label="Gradient Boosting",
        factory=_gboost,
        param_space={
            "classifier__n_estimators": [100, 200],
            "classifier__learning_rate": [0.05, 0.1],
            "classifier__max_depth": [2, 3, 4],
            "classifier__subsample": [0.7, 1.0],
            "classifier__min_samples_leaf": [20, 100],
            # per-split feature subsampling: several-fold faster fits on ~55 features
            "classifier__max_features": ["sqrt", 0.3],
        },
        search="random",
        rationale="Strongest classic tabular learner; sequential trees are slow, so the space is sampled "
                  "and every candidate subsamples features per split to keep fits laptop-sized.",
    ),
    # optional extra (not in the default list): fast on 220k rows, same family as the Phase-01 baseline
    "hist_gradient_boosting": ModelSpec(
        key="hist_gradient_boosting",
        label="Hist Gradient Boosting",
        factory=_hist_gboost,
        param_space={
            "classifier__learning_rate": [0.03, 0.06, 0.1],
            "classifier__max_depth": [3, 5, 8],
            "classifier__max_iter": [100, 200, 300],
            "classifier__min_samples_leaf": [20, 100, 300],
            "classifier__l2_regularization": [0.0, 1.0, 10.0],
        },
        search="random",
        rationale="Histogram boosting is much faster than GradientBoostingClassifier on large data.",
    ),
}

BASELINE_KEY = "dummy_prior"


def available_models() -> List[str]:
    return list(MODEL_REGISTRY)


def get_model_spec(key: str) -> ModelSpec:
    try:
        return MODEL_REGISTRY[key]
    except KeyError:
        raise ValueError(f"Unknown model '{key}'. Available: {available_models()}") from None


def make_baseline(seed: int) -> BaseEstimator:
    """Class-prior baseline: the score any real model must beat (reference only)."""
    return _dummy(seed)
