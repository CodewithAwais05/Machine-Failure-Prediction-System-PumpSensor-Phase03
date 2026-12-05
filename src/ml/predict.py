"""Inference with the saved Pipeline: one sensor reading or a CSV batch.

The exact fitted preprocessing (imputer, scaler, deviation baseline, encoders)
is inside the loaded Pipeline, so nothing is re-fitted at prediction time.

Input handling mirrors the Phase-01 cleaning rules that need no history:
sentinel codes (-999) and infinities become missing values, which the fitted
imputer fills with the medians learned on the training data. History-based
Phase-01 steps (IQR outlier fence per machine status, time interpolation) are
not available for isolated readings and are not applied.
"""

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.config import SENTINEL_VALUES
from src.ml.errors import PredictionInputError
from src.ml.logging_utils import get_logger
from src.ml.persist import LoadedModel, load_artifact

log = get_logger("predict")

PROBABILITY_COL = "failure_probability"
PREDICTION_COL = "predicted_breakdown"


class PumpFailurePredictor:
    """Thin, validated wrapper around a loaded model artifact."""

    def __init__(self, pipeline, metadata: Dict[str, Any]):
        self.pipeline = pipeline
        self.metadata = metadata

        schema = metadata["feature_schema"]
        self.input_columns: List[str] = list(schema["input_columns"])
        self.numeric_columns: List[str] = list(schema.get("numeric", []))
        self.threshold: float = float(metadata["decision_threshold"])

    @classmethod
    def load(cls, path: Optional[Path] = None, strict_versions: bool = False) -> "PumpFailurePredictor":
        loaded: LoadedModel = load_artifact(path, strict_versions=strict_versions)
        return cls(loaded.pipeline, loaded.metadata)

    # ------------------------------------------------------------------
    def _resolve_threshold(self, threshold: Optional[float]) -> float:
        if threshold is None:
            return self.threshold
        if not 0.0 <= float(threshold) <= 1.0:
            raise PredictionInputError(f"threshold must be between 0 and 1, got {threshold}")
        return float(threshold)

    def _align(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
        """Validate columns, coerce numerics, null sentinels; return model-ready X."""
        if not isinstance(df, pd.DataFrame):
            raise PredictionInputError("Expected a pandas DataFrame.")
        if df.empty:
            raise PredictionInputError("No rows to predict.")

        df = df.rename(columns=lambda c: str(c).strip())
        missing = [c for c in self.input_columns if c not in df.columns]
        if missing:
            preview = ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else "")
            raise PredictionInputError(
                f"Missing {len(missing)} of {len(self.input_columns)} required feature columns: {preview}"
            )

        X = df[self.input_columns].copy()  # selects AND orders columns exactly as in training
        sentinels = non_finite = 0

        for col in self.numeric_columns:
            raw = X[col]
            numeric = pd.to_numeric(raw, errors="coerce")

            bad = numeric.isna() & raw.notna()
            if bad.any():
                raise PredictionInputError(
                    f"Column '{col}' has {int(bad.sum())} non-numeric value(s), e.g. {raw[bad].iloc[0]!r}."
                )

            sentinel_mask = numeric.isin(SENTINEL_VALUES)
            inf_mask = np.isinf(numeric.to_numpy(dtype=float))
            sentinels += int(sentinel_mask.sum())
            non_finite += int(inf_mask.sum())

            X[col] = numeric.astype(float).mask(sentinel_mask | inf_mask)

        info = {
            "sentinels_nulled": sentinels,
            "non_finite_nulled": non_finite,
            "missing_values": int(X[self.numeric_columns].isna().sum().sum()) if self.numeric_columns else 0,
        }
        return X, info

    # ------------------------------------------------------------------
    def predict_dataframe(self, df: pd.DataFrame, threshold: Optional[float] = None) -> pd.DataFrame:
        """Probability and 0/1 decision for every row (indexed like ``df``)."""
        t = self._resolve_threshold(threshold)
        X, info = self._align(df)

        if info["sentinels_nulled"] or info["non_finite_nulled"]:
            log.info("Nulled %d sentinel and %d non-finite values before imputation",
                     info["sentinels_nulled"], info["non_finite_nulled"])

        proba = self.pipeline.predict_proba(X)[:, 1]

        return pd.DataFrame(
            {PROBABILITY_COL: proba, PREDICTION_COL: (proba >= t).astype(int)},
            index=df.index,
        )

    def predict_reading(
        self, readings: Mapping[str, Any], threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        """Predict for ONE reading given as {feature_name: value} (all features required)."""
        if not isinstance(readings, Mapping):
            raise PredictionInputError("readings must be a mapping of feature name -> value.")

        t = self._resolve_threshold(threshold)
        X, info = self._align(pd.DataFrame([dict(readings)]))
        proba = float(self.pipeline.predict_proba(X)[0, 1])

        warnings: List[str] = []
        if info["missing_values"]:
            warnings.append(f"{info['missing_values']} missing value(s) were imputed with training medians.")
        if info["sentinels_nulled"]:
            warnings.append(f"{info['sentinels_nulled']} sentinel value(s) treated as missing.")

        return {
            PROBABILITY_COL: proba,
            PREDICTION_COL: int(proba >= t),
            "decision_threshold": t,
            "warnings": warnings,
        }

    def predict_csv(
        self,
        source: Union[str, Path, pd.DataFrame],
        output_path: Optional[Union[str, Path]] = None,
        threshold: Optional[float] = None,
    ) -> pd.DataFrame:
        """Predict a CSV batch. Returns the input columns plus the two prediction columns."""
        if isinstance(source, pd.DataFrame):
            frame = source
        else:
            path = Path(source)
            if not path.exists():
                raise FileNotFoundError(f"CSV file not found: {path}")
            try:
                frame = pd.read_csv(path)
            except Exception as exc:
                raise PredictionInputError(f"Unable to read CSV {path}: {exc}") from exc

        frame = frame.drop(columns=[c for c in frame.columns if str(c).startswith("Unnamed")])
        preds = self.predict_dataframe(frame, threshold=threshold)
        result = pd.concat([frame, preds], axis=1)

        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            result.to_csv(output_path, index=False)
            log.info("Wrote %d predictions to %s", len(result), output_path)

        return result


# ----------------------------------------------------------------------------
# command line:  python -m src.ml.predict --csv readings.csv --out predictions.csv
# ----------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    import sys

    from src.ml.errors import ModelArtifactError
    from src.ml.logging_utils import configure_logging

    parser = argparse.ArgumentParser(description="Predict pump failure risk for a CSV of sensor readings.")
    parser.add_argument("--csv", type=Path, required=True, help="input readings (all model feature columns required)")
    parser.add_argument("--out", type=Path, default=None, help="where to write input + predictions")
    parser.add_argument("--model", type=Path, default=None, help="model artifact (default: outputs/models/...)")
    parser.add_argument("--threshold", type=float, default=None, help="override the saved decision threshold")
    args = parser.parse_args(argv)

    configure_logging()
    try:
        predictor = PumpFailurePredictor.load(args.model)
        result = predictor.predict_csv(args.csv, output_path=args.out, threshold=args.threshold)
    except (ModelArtifactError, PredictionInputError, FileNotFoundError) as exc:
        log.error("Prediction failed: %s", exc)
        return 2

    flagged = int(result[PREDICTION_COL].sum())
    print(f"{len(result)} rows scored, {flagged} flagged as likely breakdown "
          f"(threshold {args.threshold if args.threshold is not None else predictor.threshold:.4f}).")
    if args.out is None:
        print(result[[PROBABILITY_COL, PREDICTION_COL]].head(10).to_string())
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
