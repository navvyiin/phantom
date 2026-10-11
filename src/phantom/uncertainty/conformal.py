"""Split-conformal intervals for scalar regression."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def conformal_quantile(scores: ArrayLike, alpha: float = 0.1) -> float:
    """Finite-sample split-conformal quantile of nonconformity scores.

    For n calibration scores, use order statistic k=ceil((n+1)(1-alpha)).
    When k > n the mathematically correct threshold is +infinity. Coverage is
    marginal and requires exchangeability between calibration and test samples.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    if s.size == 0:
        raise ValueError("At least one calibration score is required")
    if np.isnan(s).any():
        raise ValueError("Nonconformity scores must not contain NaN")
    if np.any(s < 0):
        raise ValueError("Nonconformity scores must be non-negative")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    k = math.ceil((s.size + 1) * (1.0 - alpha))
    if k > s.size:
        return float("inf")
    return float(np.partition(s, k - 1)[k - 1])


def regression_interval(
    prediction: float,
    scale: float,
    quantile: float,
) -> tuple[float, float]:
    """Return a symmetric conformal interval around a scalar prediction.

    ``scale`` may be a positive input-dependent scale estimate; calibration
    scores should then have been computed as abs(y - prediction) / scale.
    """
    if not np.isfinite(prediction):
        raise ValueError("prediction must be finite")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    if quantile < 0 or np.isnan(quantile):
        raise ValueError("quantile must be non-negative and not NaN")
    radius = float(scale) * float(quantile)
    return float(prediction - radius), float(prediction + radius)
