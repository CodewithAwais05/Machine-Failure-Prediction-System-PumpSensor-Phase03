import numpy as np
import pandas as pd
import pytest

from src.config import POINT_ENGINEERED_COLS, SENSOR_COLS, TARGET
from src.features import deviation_features
from src.ml.data import build_feature_spec
from src.ml.pipelines import build_pipeline
from src.ml.transformers import DeviationFeatures
from sklearn.linear_model import LogisticRegression
from tests.synthetic import make_pump_frame


def test_matches_phase1_deviation_features():
    """Same maths as src/features.py when given the same baseline."""
    df = make_pump_frame(n_rows=3000, n_events=2, n_sensors=52, horizon_min=100, recover_rows=100, constant_last_sensor=True)
    df["sensor_20"] = 0.0  # zero-reading sensor exercises n_zero_sensors
    X = df[SENSOR_COLS]

    t = DeviationFeatures(healthy_only=False).fit(X)
    stats = {c: {"mean": float(t.mean_[i]), "std": float(t.std_[i])} for i, c in enumerate(SENSOR_COLS)}

    expected = deviation_features(df, stats)[POINT_ENGINEERED_COLS].to_numpy()
    np.testing.assert_allclose(t.transform(X), expected, rtol=1e-10, atol=1e-10)
    assert list(t.get_feature_names_out()) == POINT_ENGINEERED_COLS


def test_baseline_uses_only_healthy_training_rows():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (500, 4))
    y = np.zeros(500, dtype=int)
    y[400:] = 1
    X[400:] += 50  # failure rows far away: must not shift the baseline

    t = DeviationFeatures().fit(X, y)
    np.testing.assert_allclose(t.mean_, X[:400].mean(0))
    assert t.n_reference_rows_ == 400


def test_pipeline_baseline_is_fitted_on_training_rows_only():
    """Leakage check: statistics inside the Pipeline come from the rows passed to fit(), nothing else."""
    from sklearn.preprocessing import StandardScaler  # noqa: F401

    df = make_pump_frame(n_rows=6000, n_events=3, horizon_min=100)
    spec = build_feature_spec(df)
    train = df.iloc[:3000]
    pipe = build_pipeline(LogisticRegression(max_iter=500), spec).fit(train[spec.all], train[TARGET])

    dev = pipe.named_steps["preprocess"].named_transformers_["dev"].named_steps["deviation"]
    healthy = train.loc[train[TARGET] == 0, spec.sensors]
    np.testing.assert_allclose(dev.mean_, healthy.mean().to_numpy(), rtol=1e-9)
    assert not np.allclose(dev.mean_, df[spec.sensors].mean().to_numpy())  # differs from full-data mean


def test_constant_sensor_gives_finite_output():
    X = np.column_stack([np.full(100, 5.0), np.random.default_rng(1).normal(size=100)])
    out = DeviationFeatures(healthy_only=False).fit(X).transform(X)
    assert np.isfinite(out).all() and out.shape == (100, 4)


def test_counts_zero_sensors():
    X = np.array([[0.0, 1.0, 0.0], [2.0, 3.0, 4.0], [1.0, 2.0, 3.0]])
    out = DeviationFeatures(healthy_only=False).fit(X).transform(X)
    assert out[:, 3].tolist() == [2, 0, 0]


def test_rejects_wrong_width_and_nan():
    t = DeviationFeatures().fit(np.random.default_rng(0).normal(size=(50, 3)))
    with pytest.raises(ValueError, match="3 sensors"):
        t.transform(np.zeros((5, 4)))
    with pytest.raises(ValueError):
        t.transform(np.array([[1.0, np.nan, 2.0]]))
    with pytest.raises(Exception):
        DeviationFeatures().transform(np.zeros((2, 3)))  # not fitted
