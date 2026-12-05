import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import STATUS_COL, TARGET
from src.ml.data import build_feature_spec
from src.ml.pipelines import build_pipeline, build_preprocessor
from tests.synthetic import make_pump_frame


@pytest.fixture(scope="module")
def df():
    return make_pump_frame(n_rows=4000, n_events=3, horizon_min=100, recover_rows=100)


def fit(df, spec, **kw):
    return build_pipeline(LogisticRegression(max_iter=1000), spec, **kw).fit(df[spec.all], df[TARGET])


def test_numeric_pipeline_structure_and_feature_count(df):
    spec = build_feature_spec(df)
    pipe = fit(df, spec)
    names = pipe.named_steps["preprocess"].get_feature_names_out()

    assert [n for n, _ in pipe.steps] == ["preprocess", "classifier"]
    assert len(names) == len(spec.numeric) + 4
    assert "dev__deviation_mean_abs" in names and "num__sensor_00" in names
    assert pipe.predict_proba(df[spec.all]).shape == (len(df), 2)


def test_deviation_features_can_be_disabled(df):
    spec = build_feature_spec(df)
    pipe = fit(df, spec, use_deviation_features=False)
    assert len(pipe.named_steps["preprocess"].get_feature_names_out()) == len(spec.numeric)


def test_categorical_branch_one_hot_and_unseen_category(df):
    d = df.copy()
    d["pump_mode"] = np.where(np.arange(len(d)) % 3 == 0, "idle", "run")
    d.loc[5:10, "pump_mode"] = np.nan  # missing categories get imputed
    spec = build_feature_spec(d)
    assert spec.categorical == ["pump_mode"]

    pipe = fit(d, spec)
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    assert {"cat__pump_mode_idle", "cat__pump_mode_run"} <= set(names)

    unseen = d[spec.all].head(3).copy()
    unseen["pump_mode"] = "never_seen"
    assert np.isfinite(pipe.predict_proba(unseen)).all()


def test_missing_values_are_imputed_not_dropped(df):
    spec = build_feature_spec(df)
    X = df[spec.all].copy()
    X.loc[X.index[:50], "sensor_01"] = np.nan
    pipe = build_pipeline(LogisticRegression(max_iter=1000), spec).fit(X, df[TARGET])
    assert np.isfinite(pipe.predict_proba(X)).all()

    imputer = pipe.named_steps["preprocess"].named_transformers_["num"].named_steps["impute"]
    assert imputer.statistics_[spec.numeric.index("sensor_01")] == pytest.approx(df["sensor_01"].median(), rel=0.05)


def test_all_nan_column_is_kept_not_silently_dropped(df):
    X = df.copy()
    X["sensor_02"] = np.nan
    spec = build_feature_spec(X)
    pipe = fit(X, spec)
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    assert "num__sensor_02" in names and len(names) == len(spec.numeric) + 4


def test_column_order_at_inference_does_not_matter(df):
    spec = build_feature_spec(df)
    pipe = fit(df, spec)
    X = df[spec.all].head(20)
    np.testing.assert_allclose(pipe.predict_proba(X), pipe.predict_proba(X[X.columns[::-1]]))


def test_missing_feature_column_fails_loudly(df):
    spec = build_feature_spec(df)
    pipe = fit(df, spec)
    with pytest.raises(ValueError):
        pipe.predict_proba(df[spec.all].drop(columns=["sensor_00"]))


def test_empty_spec_raises():
    from src.ml.data import FeatureSpec

    with pytest.raises(ValueError, match="No feature branches"):
        build_preprocessor(FeatureSpec(numeric=[], categorical=[], sensors=[]))


def test_no_target_or_status_in_preprocessed_features(df):
    spec = build_feature_spec(df)
    names = " ".join(fit(df, spec).named_steps["preprocess"].get_feature_names_out())
    for banned in (TARGET, STATUS_COL, "timestamp", "machine"):
        assert banned not in names
