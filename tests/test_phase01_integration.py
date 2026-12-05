"""Phase 01 ETL output -> Phase 02 ML, using the REAL Phase-01 modules on SYNTHETIC raw data."""

import numpy as np
import pandas as pd
import pytest

import src.load as load_module
from src import config
from src.ml.data import load_processed
from src.ml.predict import PROBABILITY_COL, PumpFailurePredictor
from src.ml.settings import TrainConfig
from src.ml.train import train_and_evaluate
from src.pipeline import run_pipeline
from tests.synthetic import write_raw_csv

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def etl(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("etl")
    raw = write_raw_csv(tmp / "sensor.csv", n_rows=30_000, n_events=4, horizon_min=config.HORIZON_MIN,
                        recover_rows=300, seed=3)

    mp = pytest.MonkeyPatch()
    mp.setattr(load_module, "DB_PATH", tmp / "maintenance.db")
    mp.setattr(load_module, "PROCESSED_CSV", tmp / "clean_features.csv")
    try:
        result = run_pipeline(source=raw, save=True, inject_noise=True, noise_level=1.0, make_figs=False)
    finally:
        mp.undo()
    return {"result": result, "csv": tmp / "clean_features.csv", "raw": raw, "tmp": tmp}


def test_phase1_output_has_expected_schema(etl):
    final = etl["result"]["final"]
    assert config.TARGET in final.columns and "deviation_mean_abs" in final.columns
    assert "sensor_15" not in final.columns  # dead sensor dropped by Phase 01
    assert etl["result"]["report"]["missing_after_cleaning"] == 0
    assert etl["csv"].exists()


def test_ml_reads_phase1_csv_without_engineered_columns(etl):
    df = load_processed(etl["csv"])
    assert len(df) == len(etl["result"]["final"])
    assert list(df.columns) == [config.TIME_COL, config.STATUS_COL, config.TARGET] + config.SENSOR_COLS
    assert df[config.TARGET].equals(etl["result"]["final"][config.TARGET].astype("int8"))


def test_train_and_predict_on_real_phase1_output(etl):
    cfg = TrainConfig(data_path=etl["csv"], model_dir=etl["tmp"] / "models",
                      models=["logistic_regression", "decision_tree"], n_iter=2, search_stride=4, n_jobs=1)
    s = train_and_evaluate(cfg)

    schema = s["metadata"]["feature_schema"]
    assert schema["input_columns"] == config.SENSOR_COLS            # 51 sensors, nothing silently dropped
    assert set(schema["excluded"]) >= {config.STATUS_COL, config.TARGET, config.TIME_COL}
    assert 0 < s["metrics"]["test"]["n_positive"] < s["metrics"]["test"]["n_samples"]

    # predict from the RAW sensor file (52 sensors incl. dead one, -999 sentinel, string timestamps)
    raw = pd.read_csv(etl["raw"]).iloc[1000:1100].copy()
    raw.loc[raw.index[0], "sensor_04"] = -999
    predictor = PumpFailurePredictor.load(s["paths"]["artifact"])
    out = predictor.predict_csv(raw)
    assert len(out) == 100 and out[PROBABILITY_COL].between(0, 1).all()
