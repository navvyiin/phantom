"""ROC/PR curve summaries and scene-level metric helpers."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def binary_curves(labels: ArrayLike, scores: ArrayLike, thresholds: ArrayLike | None = None) -> dict[str, np.ndarray]:
    """Compute ROC/PR coordinates without a scikit-learn dependency."""
    y = np.asarray(labels, dtype=bool).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    if y.shape != s.shape or y.size == 0 or np.any(~np.isfinite(s)):
        raise ValueError("labels and finite scores must be non-empty arrays of the same shape")
    if thresholds is None:
        ts = np.concatenate(([np.inf], np.unique(s)[::-1], [-np.inf]))
    else:
        ts = np.asarray(thresholds, dtype=np.float64).ravel()
    positives, negatives = int(y.sum()), int((~y).sum())
    if positives == 0 or negatives == 0:
        raise ValueError("ROC requires both positive and negative examples")
    tpr, fpr, precision, recall = [], [], [], []
    for threshold in ts:
        pred = s >= threshold
        tp = int(np.sum(pred & y)); fp = int(np.sum(pred & ~y)); fn = positives - tp
        tpr.append(tp / positives); fpr.append(fp / negatives)
        precision.append(tp / (tp + fp) if tp + fp else 1.0)
        recall.append(tp / positives)
    return {"thresholds": ts, "tpr": np.asarray(tpr), "fpr": np.asarray(fpr), "precision": np.asarray(precision), "recall": np.asarray(recall)}


def area_under_curve(x: ArrayLike, y: ArrayLike) -> float:
    xx, yy = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if xx.ndim != 1 or yy.shape != xx.shape or xx.size < 2:
        raise ValueError("x and y must be matching 1-D arrays with at least two values")
    order = np.argsort(xx)
    return float(np.trapezoid(yy[order], xx[order]))


def scene_detection_metrics(tp: int, fp: int, fn: int, searched_area_km2: float) -> dict[str, float]:
    if min(tp, fp, fn) < 0 or searched_area_km2 <= 0:
        raise ValueError("Counts must be non-negative and area positive")
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "false_alarms_per_100_km2": fp * 100.0 / searched_area_km2}
