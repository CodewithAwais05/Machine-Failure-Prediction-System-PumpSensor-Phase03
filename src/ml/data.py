"""Data preparation for the Phase-02 ML pipeline.

Reads the Phase-01 ETL output (``data/processed/clean_features.csv``), validates
it, decides which columns are model inputs and creates a leak-free, time-ordered
train / test split.

Leakage rules enforced here
---------------------------
* ``machine_status`` defines the target  -> never a feature.
* ``timestamp`` is an identifier         -> never a feature.
* Phase-01 engineered columns (``*_z``, ``deviation_*``, ``n_*_sensors``) were
  computed with the healthy baseline of the WHOLE dataset (test period
  included) -> not used as inputs; the equivalent features are re-fitted inside
  the sklearn Pipeline on the training data only (see transformers.py).
* The split is chronological and event based, never shuffled.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from src import config
from src.config import (
    ALL_SENSOR_COLS,
    ENGINEERED_NUMERIC_COLS,
    ROLLING_ENGINEERED_COLS,
    STATUS_COL,
    TARGET,
    TIME_COL,
    VALID_STATUS,
)
from src.ml.errors import DataValidationError
from src.ml.logging_utils import get_logger
from src.ml.settings import TrainConfig

log = get_logger("data")


# ----------------------------------------------------------------------------
# data structures
# ----------------------------------------------------------------------------
@dataclass
class FeatureSpec:
    """Which columns the model uses and how they are treated."""

    numeric: List[str]
    categorical: List[str]
    sensors: List[str]  # numeric columns that are raw sensors (deviation features use these)
    excluded: Dict[str, str] = field(default_factory=dict)  # column -> reason

    @property
    def all(self) -> List[str]:
        """Model input columns in the exact order the Pipeline expects them."""
        return list(self.numeric) + list(self.categorical)

    def to_dict(self) -> dict:
        return {
            "numeric": list(self.numeric),
            "categorical": list(self.categorical),
            "sensors": list(self.sensors),
            "input_columns": self.all,
            "excluded": dict(self.excluded),
        }


@dataclass
class SplitData:
    """Train / test partition plus everything needed to describe it."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    groups_train: np.ndarray
    spec: FeatureSpec
    info: dict


# ----------------------------------------------------------------------------
# column rules
# ----------------------------------------------------------------------------
def exclusion_reason(col: str) -> Optional[str]:
    """Why ``col`` must not be a model input (None = it may be a feature)."""
    if col == TIME_COL:
        return "timestamp is an identifier (time order is handled by the split)"
    if col == STATUS_COL:
        return "machine_status defines the target (leakage)"
    if col == TARGET:
        return "target column"
    if col in ROLLING_ENGINEERED_COLS:
        return "rolling feature needs history; not available for a single reading"
    if col in ENGINEERED_NUMERIC_COLS or col.endswith("_z"):
        return "Phase-01 feature built with full-dataset statistics; re-fitted inside the Pipeline"
    if col.startswith("Unnamed"):
        return "running index column"
    return None


def read_header(path: Path) -> List[str]:
    """Column names of a CSV without reading its rows."""
    try:
        return [str(c).strip() for c in pd.read_csv(path, nrows=0).columns]
    except Exception as exc:  # unreadable / not a csv
        raise DataValidationError(f"Cannot read CSV header of {path}: {exc}") from exc


# ----------------------------------------------------------------------------
# loading + validation
# ----------------------------------------------------------------------------
def load_processed(path: Path = config.PROCESSED_CSV, build_if_missing: bool = False) -> pd.DataFrame:
    """Load the Phase-01 processed CSV, reading ONLY the columns the ML code can use.

    The file has ~110 columns (z-scores, engineered features); reading just the
    needed ones keeps memory low on a 220k-row dataset.
    """
    path = Path(path)

    if not path.exists():
        if build_if_missing and path == Path(config.PROCESSED_CSV):
            log.warning("%s not found - running the Phase-01 ETL to create it", path)
            from src.pipeline import run_pipeline  # lazy: pulls in matplotlib

            run_pipeline(save=True, make_figs=False)
        if not path.exists():
            raise FileNotFoundError(
                f"Processed data not found: {path}. Run the Phase-01 pipeline first "
                f"(`python -m src.pipeline`) or pass --build-data."
            )

    header = read_header(path)

    required = [TIME_COL, STATUS_COL, TARGET]
    missing = [c for c in required if c not in header]
    if missing:
        raise DataValidationError(f"{path.name} is missing required columns: {missing}")

    candidates = [c for c in header if exclusion_reason(c) is None]

    skipped: Dict[str, int] = {}
    for c in header:
        reason = exclusion_reason(c)
        if reason is not None:
            skipped[reason] = skipped.get(reason, 0) + 1
    log.info("Reading %d of %d columns from %s", len(candidates) + len(required), len(header), path.name)
    for reason, n in skipped.items():
        log.info("  not a feature (%d column%s): %s", n, "" if n == 1 else "s", reason)

    usecols = required + candidates
    try:
        df = pd.read_csv(path, usecols=lambda c: str(c).strip() in usecols, parse_dates=[TIME_COL])
    except Exception as exc:
        raise DataValidationError(f"Unable to read {path}: {exc}") from exc

    df.columns = [str(c).strip() for c in df.columns]
    df = df[usecols]  # deterministic column order

    log.info("Loaded %d rows x %d columns (%.1f MB in memory)",
             len(df), df.shape[1], df.memory_usage(deep=True).sum() / 1e6)

    return validate_frame(df)


def validate_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Check the processed frame and make it model-ready (raises DataValidationError).

    Checks: required columns, binary target without NaN, both classes present,
    valid timestamps in time order, valid status labels, BROKEN rows labelled 1.
    Non-finite sensor values become NaN (the Pipeline imputes them).
    """
    missing = [c for c in (TIME_COL, STATUS_COL, TARGET) if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")
    if df.empty:
        raise DataValidationError("The dataset is empty.")

    df = df.copy(deep=False)

    # ---- target -----------------------------------------------------------
    target = pd.to_numeric(df[TARGET], errors="coerce")
    if target.isna().any():
        raise DataValidationError(
            f"Target '{TARGET}' has {int(target.isna().sum())} missing / non-numeric values."
        )
    bad = sorted(set(target.unique()) - {0, 1})
    if bad:
        raise DataValidationError(f"Target '{TARGET}' must be binary 0/1, found values: {bad}")
    df[TARGET] = target.astype("int8")

    if df[TARGET].nunique() < 2:
        raise DataValidationError(
            f"Target '{TARGET}' contains a single class; at least one failure and one healthy row are required."
        )

    # ---- timestamp ----------------------------------------------------------
    ts = pd.to_datetime(df[TIME_COL], errors="coerce")
    if ts.isna().any():
        raise DataValidationError(f"{int(ts.isna().sum())} invalid timestamps in '{TIME_COL}'.")
    df[TIME_COL] = ts

    if not ts.is_monotonic_increasing:
        log.warning("Rows are not in time order - sorting by %s (stable)", TIME_COL)
        df = df.sort_values(TIME_COL, kind="stable")
    df = df.reset_index(drop=True)

    if df[TIME_COL].duplicated().any():
        log.warning("%d duplicated timestamps found", int(df[TIME_COL].duplicated().sum()))

    # ---- status ---------------------------------------------------------------
    status = df[STATUS_COL].astype("string").str.strip().str.upper()
    unknown = sorted(set(status.dropna().unique()) - set(VALID_STATUS))
    if status.isna().any() or unknown:
        raise DataValidationError(f"Invalid {STATUS_COL} values: {unknown or 'missing'}")
    df[STATUS_COL] = status.astype(str)

    broken_unlabelled = int(((df[STATUS_COL] == "BROKEN") & (df[TARGET] == 0)).sum())
    if broken_unlabelled:
        raise DataValidationError(
            f"{broken_unlabelled} BROKEN rows have {TARGET}=0 - the file was not built with "
            f"the Phase-01 target logic."
        )

    # ---- non-finite sensor values -> NaN --------------------------------------
    for col in df.columns:
        if col in (TIME_COL, STATUS_COL, TARGET) or not ptypes.is_float_dtype(df[col]):
            continue
        inf_mask = np.isinf(df[col].to_numpy())
        if inf_mask.any():
            log.warning("%s: %d infinite values set to NaN", col, int(inf_mask.sum()))
            df[col] = df[col].mask(inf_mask)

    return df


# ----------------------------------------------------------------------------
# feature discovery
# ----------------------------------------------------------------------------
def build_feature_spec(df: pd.DataFrame) -> FeatureSpec:
    """Decide numeric vs categorical model inputs automatically from the dtypes.

    Nothing is silently dropped: every excluded column is recorded with a reason,
    and suspicious-but-kept columns (constant, all-missing) are logged.
    """
    numeric: List[str] = []
    categorical: List[str] = []
    excluded: Dict[str, str] = {}

    for col in df.columns:
        reason = exclusion_reason(col)
        if reason is not None:
            excluded[col] = reason
            continue

        series = df[col]
        if ptypes.is_bool_dtype(series):
            categorical.append(col)
        elif ptypes.is_numeric_dtype(series):
            numeric.append(col)
        elif ptypes.is_datetime64_any_dtype(series):
            excluded[col] = "datetime column (not a model input)"
        else:
            categorical.append(col)

    if not (numeric or categorical):
        raise DataValidationError("No usable feature columns found after leakage exclusions.")

    sensor_set = set(ALL_SENSOR_COLS)
    sensors = [c for c in numeric if c in sensor_set]

    for col in numeric + categorical:
        series = df[col]
        if series.isna().all():
            log.warning("Feature %s is entirely missing (kept; imputed with a constant)", col)
        elif series.nunique(dropna=True) <= 1:
            log.warning("Feature %s is constant (kept; carries no signal)", col)

    return FeatureSpec(numeric=numeric, categorical=categorical, sensors=sensors, excluded=excluded)


def assert_no_leakage(columns: List[str]) -> None:
    """Hard guard: target / status / timestamp can never be model inputs."""
    forbidden = [c for c in columns if c in config.LEAKY_COLS or c in (TIME_COL, TARGET, STATUS_COL)]
    if forbidden:
        raise DataValidationError(f"Leakage guard: forbidden columns among features: {forbidden}")


# ----------------------------------------------------------------------------
# splitting
# ----------------------------------------------------------------------------
def event_split_index(y: np.ndarray, test_event_fraction: float) -> Tuple[int, int, int]:
    """Row position where the test set starts, plus (total events, test events).

    Same rule as the Phase-01 baseline (src/model.py): the last
    ``test_event_fraction`` of failure EVENTS (runs of target==1) and everything
    after the start of their warning window form the test set. With fewer than
    3 events it falls back to a plain 80/20 chronological cut.
    """
    y = np.asarray(y)
    prev = np.concatenate(([0], y[:-1]))
    starts = np.flatnonzero((y == 1) & (prev != 1))
    n_events = len(starts)

    if n_events >= 3:
        n_test = max(1, int(round(n_events * test_event_fraction)))
        cut = int(starts[n_events - n_test])
    else:
        cut = int(len(y) * 0.8)
        n_test = int((starts >= cut).sum())

    return cut, n_events, n_test


def make_groups(y: np.ndarray) -> np.ndarray:
    """Group id per row so that a failure episode is never split across CV folds.

    A group is a stretch of rows that ENDS with a failure warning window: healthy
    rows, then the run of target==1 rows. A new group starts at the first 0
    after a run. Minute-level rows are almost identical to their neighbours, so
    ordinary row-wise CV folds would leak the validation fold into training.
    """
    y = np.asarray(y)
    prev = np.concatenate(([0], y[:-1]))
    run_ended = (prev == 1) & (y == 0)
    return np.cumsum(run_ended).astype("int64")


def prepare_split(df: pd.DataFrame, cfg: TrainConfig) -> SplitData:
    """Create the chronological train / test split and the feature specification."""
    n_in = len(df)

    if config.TARGET_MODE == "early_warning" and cfg.exclude_status:
        keep = ~df[STATUS_COL].isin(cfg.exclude_status)
        df = df.loc[keep].reset_index(drop=True)
        log.info("Early-warning mode: excluded %d %s rows (not healthy, not a warning phase)",
                 n_in - len(df), "/".join(cfg.exclude_status))

    y = df[TARGET].to_numpy()
    cut, n_events, n_test_events = event_split_index(y, cfg.test_event_fraction)

    spec = build_feature_spec(df)
    assert_no_leakage(spec.all)

    X = df[spec.all]
    y_series = df[TARGET]

    X_train, X_test = X.iloc[:cut], X.iloc[cut:]
    y_train, y_test = y_series.iloc[:cut], y_series.iloc[cut:]

    for name, part in (("train", y_train), ("test", y_test)):
        if part.nunique() < 2:
            raise DataValidationError(
                f"The {name} split contains only one class ({n_events} failure events in total) - "
                f"not enough failures to train and evaluate a model."
            )

    groups_train = make_groups(y_train.to_numpy())

    ts = df[TIME_COL]
    info = {
        "rows_total": int(len(df)),
        "rows_excluded_by_status": int(n_in - len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_positive": int(y_train.sum()),
        "test_positive": int(y_test.sum()),
        "train_base_rate": float(y_train.mean()),
        "test_base_rate": float(y_test.mean()),
        "failure_events": int(n_events),
        "test_events": int(n_test_events),
        "train_events": int(n_events - n_test_events),
        "train_start": str(ts.iloc[0]),
        "train_end": str(ts.iloc[cut - 1]),
        "test_start": str(ts.iloc[cut]),
        "test_end": str(ts.iloc[-1]),
        "split": "chronological, event based (no shuffling)",
        "target_mode": config.TARGET_MODE,
    }

    log.info(
        "Split: train %d rows (%d positive, %d events) | test %d rows (%d positive, %d events) | test starts %s",
        info["train_rows"], info["train_positive"], info["train_events"],
        info["test_rows"], info["test_positive"], info["test_events"], info["test_start"],
    )

    return SplitData(X_train, y_train, X_test, y_test, groups_train, spec, info)
