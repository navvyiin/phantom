"""Benjamini-Hochberg false-discovery-rate control."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def benjamini_hochberg(p_values: ArrayLike, q: float = 0.05) -> NDArray[np.bool_]:
    """Return BH discoveries at target FDR ``q`` while preserving input order.

    Inputs must be valid marginal null p-values (and satisfy independence or
    suitable positive-dependence conditions for the classic guarantee). Neural
    detector confidence scores are not p-values and must not be passed here.
    """
    p = np.asarray(p_values, dtype=np.float64).ravel()
    if not 0.0 < q < 1.0:
        raise ValueError("q must lie strictly between 0 and 1")
    if not np.all(np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("p_values must be finite and lie in [0, 1]")
    m = p.size
    selected = np.zeros(m, dtype=bool)
    if m == 0:
        return selected
    order = np.argsort(p)
    sorted_p = p[order]
    critical = q * np.arange(1, m + 1) / m
    qualifying = np.flatnonzero(sorted_p <= critical)
    if qualifying.size:
        k = int(qualifying[-1])
        selected[order[: k + 1]] = True
    return selected


def bh_adjusted_p_values(p_values: ArrayLike) -> NDArray[np.float64]:
    """Return monotone BH-adjusted p-values (q-values) in the original order."""
    p = np.asarray(p_values, dtype=np.float64).ravel()
    if not np.all(np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("p_values must be finite and lie in [0, 1]")
    m = p.size
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p)
    sorted_p = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    adjusted_sorted = sorted_p * m / ranks
    adjusted_sorted = np.minimum.accumulate(adjusted_sorted[::-1])[::-1]
    adjusted_sorted = np.clip(adjusted_sorted, 0.0, 1.0)
    adjusted = np.empty_like(adjusted_sorted)
    adjusted[order] = adjusted_sorted
    return adjusted
