"""Metric and bootstrap helpers for chip/full-scene detection evaluation."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from phantom.statistics.roc import scene_detection_metrics


def average_precision_from_curve(recall: ArrayLike, precision: ArrayLike) -> float:
    r, p = np.asarray(recall, dtype=float), np.asarray(precision, dtype=float)
    if r.shape != p.shape or r.ndim != 1 or r.size == 0:
        raise ValueError("recall and precision must be matching non-empty vectors")
    order = np.argsort(r); r, p = r[order], p[order]
    r = np.concatenate(([0.0], r, [1.0])); p = np.concatenate(([0.0], p, [0.0]))
    for i in range(p.size-2, -1, -1):
        p[i] = max(p[i], p[i+1])
    idx = np.where(r[1:] != r[:-1])[0]
    return float(np.sum((r[idx+1] - r[idx]) * p[idx+1]))


def bootstrap_scene_metric(values_by_scene: ArrayLike, *, confidence: float = 0.95, n_bootstrap: int = 5000, seed: int = 2026) -> dict[str, float]:
    values = np.asarray(values_by_scene, dtype=float).ravel()
    if values.size < 2 or np.any(~np.isfinite(values)):
        raise ValueError("At least two finite independent scene-level values are required")
    if not 0 < confidence < 1 or n_bootstrap < 100:
        raise ValueError("Invalid confidence or bootstrap count")
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n_bootstrap, values.size), replace=True).mean(axis=1)
    alpha = (1-confidence)/2
    return {"mean": float(values.mean()), "lower": float(np.quantile(samples, alpha)), "upper": float(np.quantile(samples, 1-alpha)), "confidence": confidence, "n_scenes": int(values.size)}


def evaluate_counts(tp: int, fp: int, fn: int, area_km2: float) -> dict[str, float]:
    return scene_detection_metrics(tp, fp, fn, area_km2)
