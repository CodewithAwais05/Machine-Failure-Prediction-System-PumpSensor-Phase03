"""Training configuration: one dataclass, defaults taken from src.config."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from src import config


@dataclass
class TrainConfig:
    """All options that influence training. Everything is adjustable from the CLI."""

    data_path: Path = config.PROCESSED_CSV
    model_dir: Path = config.ML_MODEL_DIR
    models: List[str] = field(default_factory=lambda: list(config.ML_DEFAULT_MODELS))

    random_state: int = config.RANDOM_STATE
    test_event_fraction: float = config.TEST_EVENT_FRACTION
    exclude_status: List[str] = field(default_factory=lambda: list(config.MODEL_EXCLUDE_STATUS))

    cv_folds: int = config.ML_CV_FOLDS
    n_iter: int = config.ML_SEARCH_N_ITER
    search_stride: int = config.ML_SEARCH_STRIDE
    n_jobs: int = config.ML_SEARCH_N_JOBS
    primary_scoring: str = config.ML_PRIMARY_SCORING
    recall_target: float = config.ML_RECALL_TARGET

    use_deviation_features: bool = config.ML_USE_DEVIATION_FEATURES
    model_version: str = config.ML_MODEL_VERSION

    # if the processed CSV does not exist, run the Phase-01 ETL to create it
    build_data_if_missing: bool = False

    def __post_init__(self) -> None:
        self.data_path = Path(self.data_path)
        self.model_dir = Path(self.model_dir)

        if self.cv_folds < 2:
            raise ValueError("cv_folds must be >= 2")
        if self.search_stride < 1:
            raise ValueError("search_stride must be >= 1")
        if self.n_iter < 1:
            raise ValueError("n_iter must be >= 1")
        if self.n_jobs == 0:
            raise ValueError("n_jobs must not be 0")
        if not 0.0 < self.recall_target <= 1.0:
            raise ValueError("recall_target must be in (0, 1]")
        if not 0.0 < self.test_event_fraction < 1.0:
            raise ValueError("test_event_fraction must be in (0, 1)")
        if not self.models:
            raise ValueError("at least one model must be requested")

    def to_dict(self) -> Dict[str, Any]:
        """JSON-friendly copy (paths become strings)."""
        out = asdict(self)
        out["data_path"] = str(self.data_path)
        out["model_dir"] = str(self.model_dir)
        return out
