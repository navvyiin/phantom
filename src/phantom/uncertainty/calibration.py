"""Confidence calibration, expected calibration error, and reliability data."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp


@dataclass(frozen=True)
class CalibrationSummary:
    temperature: float
    ece: float
    brier: float
    negative_log_likelihood: float
    reliability: dict[str, list[float] | list[int]]


def _validate_logits_labels(logits: ArrayLike, labels: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    z = np.asarray(logits, dtype=float)
    y = np.asarray(labels, dtype=int).ravel()
    if z.ndim != 2 or z.shape[0] != y.size or z.shape[0] < 1:
        raise ValueError("logits must be (n_samples,n_classes) and labels length n_samples")
    if np.any(~np.isfinite(z)) or np.any(y < 0) or np.any(y >= z.shape[1]):
        raise ValueError("Non-finite logits or class labels out of range")
    return z, y


def softmax(logits: ArrayLike, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=float)
    if temperature <= 0 or not np.isfinite(temperature) or z.ndim != 2:
        raise ValueError("temperature must be positive and logits 2-D")
    q = z / temperature
    return np.exp(q - logsumexp(q, axis=1, keepdims=True))


def fit_temperature(logits: ArrayLike, labels: ArrayLike) -> float:
    """Fit one positive scalar temperature by held-out negative log-likelihood."""
    z, y = _validate_logits_labels(logits, labels)
    def objective(log_t: float) -> float:
        p = softmax(z, float(np.exp(log_t)))
        return float(-np.mean(np.log(np.maximum(p[np.arange(y.size), y], np.finfo(float).tiny))))
    result = minimize_scalar(objective, bounds=(-5.0, 5.0), method="bounded", options={"xatol": 1e-7})
    if not result.success:
        raise RuntimeError("Temperature scaling optimisation failed")
    return float(np.exp(result.x))


def expected_calibration_error(probabilities: ArrayLike, labels: ArrayLike, n_bins: int = 15) -> tuple[float, dict[str, list[float] | list[int]]]:
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(labels, dtype=int).ravel()
    if p.ndim != 2 or p.shape[0] != y.size or p.shape[0] == 0 or n_bins < 1:
        raise ValueError("Invalid probabilities, labels or n_bins")
    if np.any(~np.isfinite(p)) or np.any(p < 0) or np.any(p > 1) or not np.allclose(p.sum(axis=1), 1, atol=1e-4):
        raise ValueError("Each row must be a probability distribution")
    pred = np.argmax(p, axis=1); conf = np.max(p, axis=1); correct = (pred == y)
    edges = np.linspace(0, 1, n_bins+1)
    bin_conf, bin_acc, bin_count = [], [], []
    ece = 0.0
    for i in range(n_bins):
        idx = (conf >= edges[i]) & (conf < edges[i+1] if i < n_bins-1 else conf <= edges[i+1])
        count = int(idx.sum()); bin_count.append(count)
        c = float(conf[idx].mean()) if count else 0.0
        a = float(correct[idx].mean()) if count else 0.0
        bin_conf.append(c); bin_acc.append(a)
        ece += count / y.size * abs(a - c)
    return float(ece), {"bin_edges": edges.tolist(), "mean_confidence": bin_conf, "accuracy": bin_acc, "count": bin_count}


def calibration_metrics(probabilities: ArrayLike, labels: ArrayLike) -> dict[str, float]:
    p = np.asarray(probabilities, dtype=float); y = np.asarray(labels, dtype=int).ravel()
    if p.ndim != 2 or p.shape[0] != y.size:
        raise ValueError("Shape mismatch")
    if np.any(y < 0) or np.any(y >= p.shape[1]):
        raise ValueError("Class labels out of range")
    onehot = np.eye(p.shape[1])[y]
    nll = -np.mean(np.log(np.maximum(p[np.arange(y.size), y], np.finfo(float).tiny)))
    brier = np.mean(np.sum((p-onehot)**2, axis=1))
    ece, _ = expected_calibration_error(p, y)
    return {"ece": float(ece), "brier": float(brier), "negative_log_likelihood": float(nll)}


def calibrate_logits(logits: ArrayLike, labels: ArrayLike, *, n_bins: int = 15) -> CalibrationSummary:
    z, y = _validate_logits_labels(logits, labels)
    t = fit_temperature(z, y)
    p = softmax(z, t)
    ece, reliability = expected_calibration_error(p, y, n_bins=n_bins)
    metrics = calibration_metrics(p, y)
    return CalibrationSummary(t, ece, metrics["brier"], metrics["negative_log_likelihood"], reliability)
