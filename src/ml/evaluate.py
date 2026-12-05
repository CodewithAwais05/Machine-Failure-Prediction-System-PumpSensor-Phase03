"""Evaluation metrics and decision-threshold selection.

Accuracy is reported but is NOT a meaningful headline here: with a few percent
failure rows, "always predict healthy" already scores >90 % accuracy. The
numbers to watch are recall (missed failures = false negatives), precision and
PR-AUC, which is compared against the base rate.

Every metric that cannot be computed (for example ROC-AUC when only one class is
present) is returned as ``None`` with an explanation in ``notes`` - never as an
invented number.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.ml.logging_utils import get_logger

log = get_logger("evaluate")

DEFAULT_THRESHOLD = 0.5


def threshold_for_recall(
    y_true: np.ndarray, proba: np.ndarray, recall_target: float
) -> Tuple[float, Dict[str, float]]:
    """Decision threshold with the best precision among those reaching ``recall_target``.

    Must be called with TRAINING-side (out-of-fold) predictions only; the test
    set never influences the threshold.

    Returns (threshold, {"precision": ..., "recall": ...} at that threshold on
    the supplied data). Falls back to 0.5 when the data cannot support a choice.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)

    valid = np.isfinite(proba)
    y_true, proba = y_true[valid], proba[valid]

    if len(np.unique(y_true)) < 2:
        log.warning("Threshold selection needs both classes; falling back to %.2f", DEFAULT_THRESHOLD)
        return DEFAULT_THRESHOLD, {"precision": float("nan"), "recall": float("nan")}

    precision, recall, thresholds = precision_recall_curve(y_true, proba)

    # precision/recall have one more entry than thresholds; drop the final (1, 0) point
    precision, recall = precision[:-1], recall[:-1]

    reachable = np.flatnonzero(recall >= recall_target)
    if reachable.size == 0:  # cannot normally happen (lowest threshold gives recall 1)
        log.warning("Recall target %.2f unreachable; falling back to %.2f", recall_target, DEFAULT_THRESHOLD)
        return DEFAULT_THRESHOLD, {"precision": float("nan"), "recall": float("nan")}

    best = reachable[int(np.argmax(precision[reachable]))]

    return float(thresholds[best]), {"precision": float(precision[best]), "recall": float(recall[best])}


def _operating_point(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)

    # labels=[0, 1] keeps a 2x2 matrix even if a class is absent from y_true / pred
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    positives = int(tp + fn)

    report = classification_report(
        y_true, pred, labels=[0, 1], target_names=["no_breakdown", "breakdown"],
        output_dict=True, zero_division=0,
    )

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "false_negative_rate": float(fn / positives) if positives else None,
        "confusion_matrix": {
            "labels": ["no_breakdown", "breakdown"],
            "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],  # rows = actual, cols = predicted
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        },
        "classification_report": report,
    }


def compute_metrics(
    y_true: np.ndarray, proba: np.ndarray, thresholds: Dict[str, float]
) -> dict:
    """All metrics from true labels and predicted failure probabilities."""
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)

    if y_true.shape != proba.shape:
        raise ValueError(f"y_true {y_true.shape} and proba {proba.shape} differ in shape")
    if not np.isfinite(proba).all():
        raise ValueError("Predicted probabilities contain NaN / inf.")

    notes: List[str] = []
    n_pos = int(y_true.sum())

    if n_pos == 0 or n_pos == len(y_true):
        roc_auc = pr_auc = None
        notes.append("Only one class present in y_true: ROC-AUC and PR-AUC are undefined.")
    else:
        roc_auc = float(roc_auc_score(y_true, proba))
        pr_auc = float(average_precision_score(y_true, proba))

    return {
        "n_samples": int(len(y_true)),
        "n_positive": n_pos,
        "base_rate": float(y_true.mean()) if len(y_true) else None,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "operating_points": {name: _operating_point(y_true, proba, t) for name, t in thresholds.items()},
        "notes": notes,
    }


def evaluate_pipeline(
    pipeline, X: pd.DataFrame, y: pd.Series, thresholds: Optional[Dict[str, float]] = None
) -> dict:
    """Score a FITTED Pipeline on (X, y) at one or more decision thresholds."""
    thresholds = thresholds or {"default_0.5": DEFAULT_THRESHOLD}

    classes = list(pipeline.classes_)
    if classes != [0, 1]:
        raise ValueError(f"Expected classes [0, 1], pipeline has {classes}")

    proba = pipeline.predict_proba(X)[:, 1]
    return compute_metrics(np.asarray(y), proba, thresholds)
