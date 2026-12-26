import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src import config
from src.ml.errors import ModelArtifactError, PredictionInputError
from src.ml.persist import ARTIFACT_SCHEMA_VERSION, load_artifact, save_artifact, to_jsonable
from src.ml.predict import PREDICTION_COL, PROBABILITY_COL, PumpFailurePredictor


@pytest.fixture(scope="module")
def artifact_path(trained):
    return trained["paths"]["artifact"]


@pytest.fixture(scope="module")
def predictor(artifact_path):
    return PumpFailurePredictor.load(artifact_path)


@pytest.fixture(scope="module")
def sample(trained, predictor, processed_csv):
    """Raw feature rows exactly as a user would supply them (sensors only)."""
    from src.ml.data import load_processed
    return load_processed(processed_csv)[predictor.input_columns].iloc[2000:2040].reset_index(drop=True)


# ---------------------------------------------------------------- persistence
def test_artifact_and_json_files_written(trained):
    for key in ("artifact", "metadata", "metrics"):
        assert trained["paths"][key].exists(), key
    meta = json.loads(trained["paths"]["metadata"].read_text())
    metrics = json.loads(trained["paths"]["metrics"].read_text())
    for key in ("model_version", "trained_at_utc", "feature_schema", "decision_threshold", "best_params",
                "library_versions", "config", "random_state", "preprocessed_feature_names"):
        assert key in meta, key
    assert metrics["test"]["operating_points"]["recall_target_threshold"]["confusion_matrix"]["matrix"]
    assert meta["feature_schema"]["input_columns"] == trained["metadata"]["feature_schema"]["input_columns"]


def test_roundtrip_gives_identical_predictions(trained, artifact_path, sample):
    loaded = load_artifact(artifact_path)
    assert loaded.metadata["model_key"] == trained["metadata"]["model_key"]

    from src.ml.predict import PumpFailurePredictor as P
    original = P(joblib.load(artifact_path)["pipeline"], loaded.metadata)
    np.testing.assert_allclose(
        loaded.pipeline.predict_proba(sample)[:, 1], original.pipeline.predict_proba(sample)[:, 1]
    )


def test_artifact_contains_preprocessing_and_classifier_together(artifact_path):
    pipe = load_artifact(artifact_path).pipeline
    assert [n for n, _ in pipe.steps] == ["preprocess", "classifier"]
    assert hasattr(pipe.named_steps["preprocess"], "transformers_")        # fitted
    assert hasattr(pipe.named_steps["classifier"], "classes_")


def test_missing_artifact_gives_clear_error(tmp_path):
    with pytest.raises(ModelArtifactError, match="not found"):
        load_artifact(tmp_path / "nope.joblib")


def test_corrupt_artifact_gives_clear_error(tmp_path):
    p = tmp_path / "bad.joblib"
    p.write_bytes(b"this is not a pickle")
    with pytest.raises(ModelArtifactError, match="Could not load"):
        load_artifact(p)


def test_wrong_structure_and_schema_version(tmp_path, artifact_path):
    p = tmp_path / "x.joblib"
    joblib.dump({"hello": 1}, p)
    with pytest.raises(ModelArtifactError, match="not a PumpSensor"):
        load_artifact(p)

    payload = joblib.load(artifact_path)
    payload["schema_version"] = ARTIFACT_SCHEMA_VERSION + 1
    joblib.dump(payload, p)
    with pytest.raises(ModelArtifactError, match="schema version"):
        load_artifact(p)


def test_incomplete_metadata_and_unfitted_pipeline(tmp_path, artifact_path):
    payload = joblib.load(artifact_path)
    p = tmp_path / "x.joblib"

    broken = dict(payload, metadata={k: v for k, v in payload["metadata"].items() if k != "decision_threshold"})
    joblib.dump(broken, p)
    with pytest.raises(ModelArtifactError, match="incomplete"):
        load_artifact(p)

    from sklearn.base import clone
    joblib.dump(dict(payload, pipeline=clone(payload["pipeline"])), p)
    with pytest.raises(ModelArtifactError, match="fitted"):
        load_artifact(p)


def test_schema_mismatch_between_metadata_and_pipeline(tmp_path, artifact_path):
    payload = joblib.load(artifact_path)
    meta = json.loads(json.dumps(payload["metadata"]))
    meta["feature_schema"]["input_columns"] = meta["feature_schema"]["input_columns"][::-1]
    p = tmp_path / "x.joblib"
    joblib.dump(dict(payload, metadata=meta), p)
    with pytest.raises(ModelArtifactError, match="schema"):
        load_artifact(p)


def test_version_mismatch_warns_or_raises_when_strict(tmp_path, artifact_path, caplog):
    payload = joblib.load(artifact_path)
    meta = json.loads(json.dumps(payload["metadata"]))
    meta["library_versions"]["scikit-learn"] = "0.0.1"
    p = tmp_path / "x.joblib"
    joblib.dump(dict(payload, metadata=meta), p)

    import logging
    logging.getLogger("pumpsensor.ml").propagate = True
    with caplog.at_level("WARNING"):
        load_artifact(p)
    assert "predictions may differ" in caplog.text
    with pytest.raises(ModelArtifactError, match="scikit-learn"):
        load_artifact(p, strict_versions=True)


def test_save_requires_metadata_keys(tmp_path, trained):
    with pytest.raises(ValueError, match="missing required keys"):
        save_artifact(joblib.load(trained["paths"]["artifact"])["pipeline"], {}, {}, tmp_path)


def test_to_jsonable_handles_numpy_nan_and_paths(tmp_path):
    out = to_jsonable({"a": np.float32(1.5), "b": np.array([1, 2]), "c": float("nan"), "d": tmp_path, "e": np.int64(3)})
    assert out == {"a": 1.5, "b": [1, 2], "c": None, "d": str(tmp_path), "e": 3}
    json.dumps(out)


# ---------------------------------------------------------------- single reading
def test_single_reading_matches_pipeline(predictor, sample):
    row = sample.iloc[0].to_dict()
    out = predictor.predict_reading(row)
    expected = predictor.pipeline.predict_proba(sample.iloc[[0]])[0, 1]
    assert out[PROBABILITY_COL] == pytest.approx(expected)
    assert out[PREDICTION_COL] == int(expected >= predictor.threshold)
    assert out["decision_threshold"] == predictor.threshold and out["warnings"] == []


def test_single_reading_equals_batch_row_so_nothing_is_refitted(predictor, sample):
    """If any statistics were recomputed from the batch, a 1-row call would differ from the 40-row call."""
    batch = predictor.predict_dataframe(sample)[PROBABILITY_COL].to_numpy()
    singles = [predictor.predict_reading(sample.iloc[i].to_dict())[PROBABILITY_COL] for i in (0, 7, 39)]
    np.testing.assert_allclose(singles, batch[[0, 7, 39]])


def test_missing_features_reported(predictor, sample):
    row = sample.iloc[0].to_dict()
    del row["sensor_00"], row["sensor_01"]
    with pytest.raises(PredictionInputError, match="Missing 2 of"):
        predictor.predict_reading(row)


def test_non_numeric_value_rejected(predictor, sample):
    row = sample.iloc[0].to_dict()
    row["sensor_02"] = "abc"
    with pytest.raises(PredictionInputError, match="non-numeric"):
        predictor.predict_reading(row)


def test_nan_is_imputed_with_warning_and_sentinel_equals_nan(predictor, sample):
    row = sample.iloc[0].to_dict()
    nan_row = dict(row, sensor_03=np.nan)
    sentinel_row = dict(row, sensor_03=-999.0)

    a, b = predictor.predict_reading(nan_row), predictor.predict_reading(sentinel_row)
    assert a[PROBABILITY_COL] == pytest.approx(b[PROBABILITY_COL])
    assert any("imputed" in w for w in a["warnings"]) and any("sentinel" in w for w in b["warnings"])


def test_none_value_treated_as_missing(predictor, sample):
    out = predictor.predict_reading(dict(sample.iloc[0].to_dict(), sensor_04=None))
    assert 0 <= out[PROBABILITY_COL] <= 1


def test_threshold_override_and_validation(predictor, sample):
    row = sample.iloc[0].to_dict()
    assert predictor.predict_reading(row, threshold=0.0)[PREDICTION_COL] == 1
    assert predictor.predict_reading(row, threshold=1.0)[PREDICTION_COL] == int(
        predictor.predict_reading(row)[PROBABILITY_COL] >= 1.0)
    with pytest.raises(PredictionInputError, match="between 0 and 1"):
        predictor.predict_reading(row, threshold=1.5)
    with pytest.raises(PredictionInputError):
        predictor.predict_reading([1, 2, 3])


# ---------------------------------------------------------------- CSV batch
def test_csv_batch_matches_pipeline_and_decisions(predictor, sample, tmp_path):
    p = tmp_path / "batch.csv"
    sample.to_csv(p, index=False)
    out = predictor.predict_csv(p)

    expected = predictor.pipeline.predict_proba(sample)[:, 1]
    np.testing.assert_allclose(out[PROBABILITY_COL], expected)
    assert (out[PREDICTION_COL] == (expected >= predictor.threshold).astype(int)).all()
    assert list(out.columns[:len(sample.columns)]) == list(sample.columns)  # inputs kept, predictions appended


def test_csv_column_order_extra_columns_and_index_column(predictor, sample, tmp_path):
    shuffled = sample[sample.columns[::-1]].copy()
    shuffled["unrelated"] = "x"
    shuffled["timestamp"] = "2018-01-01"
    p = tmp_path / "b.csv"
    shuffled.to_csv(p)  # also writes an unnamed index column
    out = predictor.predict_csv(p)
    np.testing.assert_allclose(out[PROBABILITY_COL], predictor.pipeline.predict_proba(sample)[:, 1])


def test_csv_with_sentinels_and_missing_cells(predictor, sample, tmp_path):
    dirty = sample.copy()
    dirty.loc[0, "sensor_00"] = -999
    dirty.loc[1, "sensor_01"] = np.nan
    dirty.loc[2, "sensor_02"] = np.inf
    out = predictor.predict_dataframe(dirty)
    assert np.isfinite(out[PROBABILITY_COL]).all()


def test_csv_output_file_written(predictor, sample, tmp_path):
    out_path = tmp_path / "sub" / "pred.csv"
    predictor.predict_csv(sample, output_path=out_path)
    written = pd.read_csv(out_path)
    assert len(written) == len(sample) and PROBABILITY_COL in written


def test_csv_errors(predictor, sample, tmp_path):
    with pytest.raises(FileNotFoundError):
        predictor.predict_csv(tmp_path / "nope.csv")

    empty = tmp_path / "empty.csv"
    sample.head(0).to_csv(empty, index=False)
    with pytest.raises(PredictionInputError, match="No rows"):
        predictor.predict_csv(empty)

    short = tmp_path / "short.csv"
    sample.drop(columns=["sensor_05"]).to_csv(short, index=False)
    with pytest.raises(PredictionInputError, match="sensor_05"):
        predictor.predict_csv(short)

    garbage = tmp_path / "g.csv"
    garbage.write_bytes(b"\x00\x01\x02")
    with pytest.raises(PredictionInputError):
        predictor.predict_csv(garbage)


def test_predict_cli(artifact_path, sample, tmp_path, capsys):
    from src.ml.predict import main

    csv, out = tmp_path / "in.csv", tmp_path / "out.csv"
    sample.to_csv(csv, index=False)

    assert main(["--csv", str(csv), "--out", str(out), "--model", str(artifact_path)]) == 0
    assert "rows scored" in capsys.readouterr().out
    assert len(pd.read_csv(out)) == len(sample)

    assert main(["--csv", str(csv), "--model", str(tmp_path / "missing.joblib")]) == 2        # no model
    assert main(["--csv", str(tmp_path / "missing.csv"), "--model", str(artifact_path)]) == 2  # no input
    sample.drop(columns=["sensor_00"]).to_csv(csv, index=False)
    assert main(["--csv", str(csv), "--model", str(artifact_path)]) == 2                        # bad schema

def test_dataframe_batch_preserves_index_and_threshold_override(predictor, sample):
    indexed = sample.iloc[:6].copy()
    indexed.index = [10, 20, 30, 40, 50, 60]

    out = predictor.predict_dataframe(indexed, threshold=0.0)

    assert out.index.tolist() == indexed.index.tolist()
    assert (out[PREDICTION_COL] == 1).all()
    assert np.isfinite(out[PROBABILITY_COL]).all()

    with pytest.raises(PredictionInputError, match="between 0 and 1"):
        predictor.predict_dataframe(indexed, threshold=1.1)
