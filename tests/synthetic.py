"""SYNTHETIC pump data for tests and offline smoke runs.

This is NOT real pump data. It imitates the structure of the Kaggle file
(minute readings, NORMAL / BROKEN / RECOVERING status, a failure warning window
before each BROKEN row, a dead sensor, a constant sensor) so the pipeline can be
exercised without the dataset. Any metric obtained on it says nothing about
real-world performance.
"""

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from src.config import ALL_SENSOR_COLS, STATUS_COL, TARGET, TIME_COL


def failure_flags(status: np.ndarray, horizon_min: int) -> np.ndarray:
    """1 if a BROKEN row occurs within the next ``horizon_min`` rows (same rule as clean.build_target)."""
    n = len(status)
    broken = np.flatnonzero(status == "BROKEN")
    if len(broken) == 0:
        return np.zeros(n, dtype=int)
    idx = np.arange(n)
    pos = np.searchsorted(broken, idx, side="left")
    nxt = broken[np.minimum(pos, len(broken) - 1)]
    return ((pos < len(broken)) & ((nxt - idx) <= horizon_min)).astype(int)


def make_pump_frame(
    n_rows: int = 12_000,
    n_events: int = 6,
    n_sensors: int = 8,
    horizon_min: int = 200,
    recover_rows: int = 300,
    seed: int = 0,
    signal: float = 3.0,
    positions: Optional[Sequence[int]] = None,
    constant_last_sensor: bool = True,
) -> pd.DataFrame:
    """Processed-style frame: timestamp, sensors, machine_status, breakdown_flag."""
    rng = np.random.default_rng(seed)
    cols = ALL_SENSOR_COLS[:n_sensors]

    mean = rng.uniform(10, 100, n_sensors)
    scale = rng.uniform(0.5, 3.0, n_sensors)
    noise = lfilter([0.6], [1, -0.8], rng.normal(size=(n_rows, n_sensors)), axis=0)  # minute-to-minute autocorrelation
    values = mean + scale * noise

    if positions is None:
        positions = np.linspace(0.15 * n_rows, 0.9 * n_rows, n_events).astype(int)

    status = np.array(["NORMAL"] * n_rows, dtype=object)

    for p in positions:
        lo = max(0, p - horizon_min)
        ramp = np.linspace(0, 1, p - lo + 1)[:, None]
        values[lo:p + 1, :3] += signal * scale[:3] * ramp                      # drifting sensors
        values[lo:p + 1, 3:4] += signal * scale[3] * ramp * rng.normal(size=(p - lo + 1, 1))  # more erratic

        status[p] = "BROKEN"
        values[p, :] = 0.0                                                      # flat-lined at failure
        stop = min(n_rows, p + 1 + recover_rows)
        status[p + 1:stop] = "RECOVERING"
        decay = np.linspace(1, 0, stop - p - 1)[:, None]
        values[p + 1:stop, :3] += 1.5 * signal * scale[:3] * decay

    if constant_last_sensor and n_sensors >= 5:
        values[:, -1] = 5.0

    df = pd.DataFrame(values, columns=cols)
    df.insert(0, TIME_COL, pd.date_range("2018-04-01", periods=n_rows, freq="min"))
    df[STATUS_COL] = status
    df[TARGET] = failure_flags(status, horizon_min).astype("int8")
    return df


def add_phase1_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Append the engineered columns Phase 01 writes to clean_features.csv (z-scores, deviation_*, rolling)."""
    out = df.copy()
    sensors = [c for c in df.columns if c in ALL_SENSOR_COLS]
    x = df[sensors].to_numpy(dtype=float)
    healthy = (df[STATUS_COL] == "NORMAL").to_numpy()
    mu, sd = x[healthy].mean(0), x[healthy].std(0)
    sd = np.where(sd > 0, sd, np.nan)
    z = np.nan_to_num((x - mu) / sd)
    for i, c in enumerate(sensors):
        out[f"{c}_z"] = z[:, i].astype("float32")
    absz = np.abs(z)
    out["deviation_mean_abs"] = absz.mean(1)
    out["deviation_max_abs"] = absz.max(1)
    out["n_sensors_beyond_3sd"] = (absz > 3).sum(1)
    out["n_zero_sensors"] = (x == 0).sum(1)
    out["deviation_roll_mean"] = pd.Series(absz.mean(1)).rolling(60, min_periods=1).mean().to_numpy()
    out["deviation_roll_std"] = pd.Series(absz.mean(1)).rolling(60, min_periods=1).std().fillna(0).to_numpy()
    return out


def write_processed_csv(df: pd.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    add_phase1_columns(df).to_csv(path, index=False)
    return path


def write_raw_csv(path: Path, **kwargs) -> Path:
    """Raw Kaggle-style file (unnamed index, 52 sensors incl. empty sensor_15, no target) for the Phase-01 ETL."""
    kwargs.setdefault("n_sensors", 52)
    df = make_pump_frame(**kwargs)
    df["sensor_15"] = np.nan  # the dead sensor of the real file
    raw = df.drop(columns=[TARGET])
    raw[TIME_COL] = raw[TIME_COL].dt.strftime("%Y-%m-%d %H:%M:%S")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(path)  # unnamed running index column, like the Kaggle file
    return path
