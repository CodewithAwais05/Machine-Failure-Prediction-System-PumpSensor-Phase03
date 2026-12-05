"""Model persistence with joblib: save / safely load the complete fitted Pipeline.

One ``.joblib`` file holds the fitted preprocessing + classifier together with
its metadata (feature schema, threshold, metrics, versions, config), so the
exact fitted transformations are reused at inference. Human / dashboard
readable copies of the metadata and metrics are written as JSON next to it.

Security note: joblib files are pickles. Only load artifacts you created.
"""

import json
import math
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
import sklearn

from src import config
from src.ml.errors import ModelArtifactError
from src.ml.logging_utils import get_logger

log = get_logger("persist")

ARTIFACT_SCHEMA_VERSION = 1

_REQUIRED_KEYS = ("schema_version", "pipeline", "metadata")
_REQUIRED_METADATA = ("model_version", "trained_at_utc", "feature_schema", "decision_threshold")


@dataclass
class LoadedModel:
    pipeline: Any
    metadata: Dict[str, Any]
    path: Path


def library_versions() -> Dict[str, str]:
    """Versions that must match for a pickled pipeline to load reliably."""
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    }


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy / pandas / Path values; NaN and inf become None."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    if isinstance(obj, (Path, pd.Timestamp)):
        return str(obj)
    return str(obj)


def _atomic_write(path: Path, writer) -> None:
    """Write to a temp file and rename, so a crash never leaves a half-written artifact."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_json(path: Path, payload: Any) -> None:
    text = json.dumps(to_jsonable(payload), indent=2, ensure_ascii=False)
    _atomic_write(path, lambda p: p.write_text(text, encoding="utf-8"))


def save_artifact(
    pipeline,
    metadata: Dict[str, Any],
    metrics: Dict[str, Any],
    model_dir: Path = config.ML_MODEL_DIR,
) -> Dict[str, Path]:
    """Save pipeline + metadata (joblib) and metadata / metrics (JSON)."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    missing = [k for k in _REQUIRED_METADATA if k not in metadata]
    if missing:
        raise ValueError(f"Metadata is missing required keys: {missing}")

    paths = {
        "artifact": model_dir / config.ML_ARTIFACT_NAME,
        "metadata": model_dir / config.ML_METADATA_NAME,
        "metrics": model_dir / config.ML_METRICS_NAME,
    }

    payload = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "pipeline": pipeline,
        "metadata": to_jsonable(metadata),
    }

    _atomic_write(paths["artifact"], lambda p: joblib.dump(payload, p, compress=3))
    write_json(paths["metadata"], metadata)
    write_json(paths["metrics"], metrics)

    log.info("Saved model artifact to %s (%.1f MB)", paths["artifact"],
             paths["artifact"].stat().st_size / 1e6)
    return paths


def load_artifact(path: Path = None, strict_versions: bool = False) -> LoadedModel:
    """Load and validate a saved model; raises ModelArtifactError with a clear reason."""
    path = Path(path) if path is not None else config.ML_MODEL_DIR / config.ML_ARTIFACT_NAME

    if not path.exists():
        raise ModelArtifactError(
            f"Model artifact not found: {path}. Train one first with `python -m src.ml.train`."
        )

    try:
        payload = joblib.load(path)
    except Exception as exc:  # corrupt file, truncated pickle, missing class, version skew
        raise ModelArtifactError(
            f"Could not load model artifact {path} ({type(exc).__name__}: {exc}). "
            f"It may be corrupt or was saved with an incompatible library version."
        ) from exc

    if not isinstance(payload, dict) or any(k not in payload for k in _REQUIRED_KEYS):
        raise ModelArtifactError(f"{path} is not a PumpSensor model artifact (unexpected structure).")

    if payload["schema_version"] != ARTIFACT_SCHEMA_VERSION:
        raise ModelArtifactError(
            f"Artifact schema version {payload['schema_version']} is not supported "
            f"(expected {ARTIFACT_SCHEMA_VERSION}). Retrain the model."
        )

    metadata, pipeline = payload["metadata"], payload["pipeline"]

    missing = [k for k in _REQUIRED_METADATA if k not in metadata]
    if missing:
        raise ModelArtifactError(f"Artifact metadata is incomplete, missing: {missing}")

    if not hasattr(pipeline, "predict_proba") or list(getattr(pipeline, "classes_", [])) != [0, 1]:
        raise ModelArtifactError("Artifact does not contain a fitted binary classification Pipeline.")

    expected = list(metadata["feature_schema"].get("input_columns", []))
    fitted = list(getattr(pipeline, "feature_names_in_", expected))
    if expected != fitted:
        raise ModelArtifactError("Feature schema in metadata does not match the fitted Pipeline.")

    saved = metadata.get("library_versions", {}).get("scikit-learn")
    if saved and saved.split(".")[:2] != sklearn.__version__.split(".")[:2]:
        message = (f"Artifact was trained with scikit-learn {saved}, "
                   f"but {sklearn.__version__} is installed; predictions may differ or fail.")
        if strict_versions:
            raise ModelArtifactError(message)
        log.warning(message)

    log.info("Loaded model %s v%s (trained %s)", metadata.get("model_key"),
             metadata["model_version"], metadata["trained_at_utc"])
    return LoadedModel(pipeline=pipeline, metadata=metadata, path=path)
