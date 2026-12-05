import numpy as np
import pandas as pd
import pytest

from src.config import ALL_SENSOR_COLS, STATUS_COL, TARGET, TIME_COL
from src.ml.data import (
    assert_no_leakage,
    build_feature_spec,
    event_split_index,
    exclusion_reason,
    load_processed,
    make_groups,
    prepare_split,
    validate_frame,
)
from src.ml.errors import DataValidationError
from src.ml.settings import TrainConfig
from tests.synthetic import make_pump_frame


def cfg(**kw):
    return TrainConfig(**kw)


# ---------------------------------------------------------------- loading
def test_load_reads_only_usable_columns(processed_csv, pump_df):
    df = load_processed(processed_csv)
    sensors = [c for c in pump_df.columns if c in ALL_SENSOR_COLS]
    assert list(df.columns) == [TIME_COL, STATUS_COL, TARGET] + sensors
    assert len(df) == len(pump_df)
    assert not any(c.endswith("_z") or c.startswith("deviation") for c in df.columns)
    assert pd.api.types.is_datetime64_any_dtype(df[TIME_COL])
    assert df[TARGET].dtype == np.int8


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Processed data not found"):
        load_processed(tmp_path / "nope.csv")


def test_load_missing_required_column(tmp_path, pump_df):
    p = tmp_path / "x.csv"
    pump_df.drop(columns=[TARGET]).to_csv(p, index=False)
    with pytest.raises(DataValidationError, match="missing required columns"):
        load_processed(p)


def test_load_garbage_file(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("")
    with pytest.raises(DataValidationError):
        load_processed(p)


# ---------------------------------------------------------------- validation
def test_validate_rejects_nonbinary_target(pump_df):
    bad = pump_df.copy()
    bad.loc[5, TARGET] = 2
    with pytest.raises(DataValidationError, match="binary"):
        validate_frame(bad)


def test_validate_rejects_missing_target_values(pump_df):
    bad = pump_df.copy()
    bad[TARGET] = bad[TARGET].astype(float)
    bad.loc[3, TARGET] = np.nan
    with pytest.raises(DataValidationError, match="missing"):
        validate_frame(bad)


def test_validate_rejects_single_class(pump_df):
    bad = pump_df.copy()
    bad[TARGET] = 0
    bad[STATUS_COL] = "NORMAL"
    with pytest.raises(DataValidationError, match="single class"):
        validate_frame(bad)


def test_validate_rejects_unlabelled_broken(pump_df):
    bad = pump_df.copy()
    i = bad.index[bad[STATUS_COL] == "BROKEN"][0]
    bad.loc[i, TARGET] = 0
    with pytest.raises(DataValidationError, match="BROKEN"):
        validate_frame(bad)


def test_validate_rejects_bad_status_and_timestamp(pump_df):
    bad = pump_df.copy()
    bad.loc[1, STATUS_COL] = "EXPLODED"
    with pytest.raises(DataValidationError, match="Invalid"):
        validate_frame(bad)

    bad = pump_df.copy()
    bad[TIME_COL] = bad[TIME_COL].astype(str)
    bad.loc[2, TIME_COL] = "not a date"
    with pytest.raises(DataValidationError, match="timestamps"):
        validate_frame(bad)


def test_validate_sorts_and_converts_inf(pump_df):
    shuffled = pump_df.sample(frac=1.0, random_state=1)
    shuffled.loc[shuffled.index[0], "sensor_00"] = np.inf
    out = validate_frame(shuffled)
    assert out[TIME_COL].is_monotonic_increasing
    assert np.isfinite(out["sensor_00"].dropna()).all()
    assert out["sensor_00"].isna().sum() == 1


def test_validate_does_not_mutate_input(pump_df):
    before = pump_df.copy()
    validate_frame(pump_df)
    pd.testing.assert_frame_equal(pump_df, before)


# ---------------------------------------------------------------- features / leakage
def test_feature_spec_detects_types_and_excludes_leaky(pump_df):
    df = pump_df.copy()
    df["pump_mode"] = np.where(np.arange(len(df)) % 2, "A", "B")
    df["flag_col"] = df.index % 3 == 0
    spec = build_feature_spec(df)

    assert "pump_mode" in spec.categorical and "flag_col" in spec.categorical
    assert set(spec.sensors) <= set(spec.numeric)
    assert all(c in ALL_SENSOR_COLS for c in spec.sensors)
    for col in (TIME_COL, STATUS_COL, TARGET):
        assert col in spec.excluded and col not in spec.all


def test_phase1_engineered_columns_are_excluded():
    for col in ["sensor_00_z", "deviation_mean_abs", "n_zero_sensors", "deviation_roll_mean", "Unnamed: 0"]:
        assert exclusion_reason(col) is not None
    assert exclusion_reason("sensor_00") is None


def test_leakage_guard():
    assert_no_leakage(["sensor_00", "sensor_01"])
    for bad in (STATUS_COL, TARGET, TIME_COL):
        with pytest.raises(DataValidationError, match="Leakage"):
            assert_no_leakage(["sensor_00", bad])


# ---------------------------------------------------------------- split
def test_event_split_matches_phase1_baseline(pump_df):
    from src.model import _split_point  # Phase-01 implementation

    ys = [
        pump_df[TARGET].to_numpy(),
        np.array([0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0]),
        np.array([0, 0, 1, 1, 0, 0, 0, 0, 0, 0]),  # < 3 events -> 80 % fallback
    ]
    for y in ys:
        mine = event_split_index(y, 0.3)
        theirs = _split_point(pd.DataFrame({TARGET: y}))
        assert mine == theirs


def test_make_groups_keeps_episodes_together():
    y = np.array([0, 0, 1, 1, 0, 0, 1, 0])
    assert make_groups(y).tolist() == [0, 0, 0, 0, 1, 1, 1, 2]


def test_prepare_split_is_chronological_and_complete(pump_df):
    df = validate_frame(pump_df)
    s = prepare_split(df, cfg())
    n_recovering = int((pump_df[STATUS_COL] == "RECOVERING").sum())

    assert s.info["rows_excluded_by_status"] == n_recovering
    assert len(s.X_train) + len(s.X_test) == len(pump_df) - n_recovering
    assert s.info["train_end"] < s.info["test_start"]
    assert s.y_train.nunique() == 2 and s.y_test.nunique() == 2
    assert s.info["failure_events"] == 6 and s.info["test_events"] == 2
    assert len(s.groups_train) == len(s.X_train)
    assert list(s.X_train.columns) == s.spec.all == list(s.X_test.columns)
    for col in (STATUS_COL, TARGET, TIME_COL):
        assert col not in s.X_train.columns


def test_prepare_split_single_class_side_raises():
    df = validate_frame(make_pump_frame(n_events=1, positions=[1500], n_rows=6000))
    with pytest.raises(DataValidationError, match="only one class"):
        prepare_split(df, cfg())
