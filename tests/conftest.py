import pytest

from src.ml.settings import TrainConfig
from src.ml.train import train_and_evaluate
from tests.synthetic import make_pump_frame, write_processed_csv


@pytest.fixture(scope="session")
def pump_df():
    """Small synthetic frame: 12k rows, 6 failure events (horizon 200 rows)."""
    return make_pump_frame()


@pytest.fixture(scope="session")
def processed_csv(tmp_path_factory, pump_df):
    return write_processed_csv(pump_df, tmp_path_factory.mktemp("data") / "clean_features.csv")


def small_config(tmp_path, data_path, **overrides) -> TrainConfig:
    params = dict(
        data_path=data_path,
        model_dir=tmp_path,
        models=["logistic_regression", "decision_tree"],
        cv_folds=3,
        n_iter=2,
        search_stride=2,
        n_jobs=1,
    )
    params.update(overrides)
    return TrainConfig(**params)


@pytest.fixture(scope="session")
def trained(tmp_path_factory, processed_csv):
    """One real (small, synthetic-data) training run shared by persistence / prediction tests."""
    out = tmp_path_factory.mktemp("model")
    cfg = small_config(out, processed_csv, models=["logistic_regression", "decision_tree", "random_forest"])
    summary = train_and_evaluate(cfg)
    summary["model_dir"] = out
    summary["cfg"] = cfg
    return summary
