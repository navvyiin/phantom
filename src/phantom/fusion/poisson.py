"""Spatial Poisson point-process summaries and unmatched-density anomaly tests."""
from __future__ import annotations
import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import poisson


def estimate_homogeneous_intensity(n_points: int, area_km2: float) -> float:
    """Maximum-likelihood homogeneous intensity in points/km²."""
    if n_points < 0 or area_km2 <= 0 or not np.isfinite(area_km2):
        raise ValueError("n_points >=0 and finite area_km2 >0 required")
    return float(n_points / area_km2)


def poisson_count_pvalue(observed_count: int, expected_count: float, *, alternative: str = "greater") -> float:
    """One-sided/ two-sided Poisson count test against expected local count."""
    if observed_count < 0 or expected_count < 0 or not np.isfinite(expected_count):
        raise ValueError("Counts and expectation must be non-negative")
    if alternative == "greater":
        return float(poisson.sf(observed_count - 1, expected_count))
    if alternative == "less":
        return float(poisson.cdf(observed_count, expected_count))
    if alternative == "two-sided":
        lower = poisson.cdf(observed_count, expected_count)
        upper = poisson.sf(observed_count - 1, expected_count)
        return float(min(1.0, 2.0*min(lower, upper)))
    raise ValueError("alternative must be greater, less or two-sided")


def point_process_log_likelihood(cell_counts: ArrayLike, intensities_per_km2: ArrayLike, cell_areas_km2: ArrayLike) -> float:
    """Binned inhomogeneous Poisson-process log-likelihood.

    For cell i, N_i is count, lambda_i is rate in detections/km², and A_i is
    cell area in km². The expected count is lambda_i*A_i.
    """
    counts = np.asarray(cell_counts, dtype=int).ravel()
    lam = np.asarray(intensities_per_km2, dtype=float).ravel()
    area = np.asarray(cell_areas_km2, dtype=float).ravel()
    if counts.shape != lam.shape or lam.shape != area.shape or counts.size == 0:
        raise ValueError("Counts, intensities and areas must be nonempty matching vectors")
    if np.any(counts < 0) or np.any(lam < 0) or np.any(~np.isfinite(lam)) or np.any(area <= 0) or np.any(~np.isfinite(area)):
        raise ValueError("Invalid counts, intensity or cell area")
    mean = lam*area
    terms = np.where(counts > 0, counts*np.log(np.maximum(mean, np.finfo(float).tiny)), 0.0) - mean - np.asarray([_log_factorial(int(n)) for n in counts])
    return float(np.sum(terms))


def _log_factorial(n: int) -> float:
    from scipy.special import gammaln
    return float(gammaln(n+1))


def local_count_anomalies(counts: ArrayLike, expected_counts: ArrayLike) -> dict[str, np.ndarray]:
    c = np.asarray(counts, dtype=int).ravel(); e = np.asarray(expected_counts, dtype=float).ravel()
    if c.shape != e.shape or c.size == 0 or np.any(c < 0) or np.any(e < 0) or np.any(~np.isfinite(e)):
        raise ValueError("counts and expected_counts must be same-shape valid vectors")
    p = np.asarray([poisson_count_pvalue(int(oc), float(ec)) for oc,ec in zip(c,e,strict=True)])
    from phantom.analytics.fdr import bh_adjusted_p_values, benjamini_hochberg
    return {"p_values": p, "q_values": bh_adjusted_p_values(p), "fdr_discoveries": benjamini_hochberg(p, q=0.05), "observed": c, "expected": e, "rate_ratio": (c+0.5)/(e+0.5)}
