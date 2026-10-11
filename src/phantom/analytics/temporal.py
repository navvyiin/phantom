"""Temporal pass summaries and bootstrap-calibrated Poisson change-point scan."""
from __future__ import annotations
import numpy as np
from numpy.typing import ArrayLike
from scipy.special import gammaln


def _poisson_log_likelihood(counts: np.ndarray) -> float:
    lam = float(counts.mean())
    if lam == 0: return 0.0
    return float(np.sum(counts*np.log(lam)-lam-gammaln(counts+1)))


def poisson_change_point(counts: ArrayLike, *, min_segment: int = 3, bootstrap_samples: int = 1999, seed: int = 2026) -> dict[str, float | int]:
    """Scan one change in Poisson rate; calibrate max statistic by parametric bootstrap."""
    x = np.asarray(counts, dtype=int).ravel()
    if x.size < 2*min_segment or np.any(x < 0) or min_segment < 1 or bootstrap_samples < 99:
        raise ValueError("Need non-negative counts, two valid segments and >=99 bootstrap samples")
    null_ll = _poisson_log_likelihood(x)
    def scan(arr: np.ndarray) -> tuple[int,float]:
        null = _poisson_log_likelihood(arr); best_i = min_segment; best = -np.inf
        for i in range(min_segment, arr.size-min_segment+1):
            ll = _poisson_log_likelihood(arr[:i])+_poisson_log_likelihood(arr[i:])
            statistic = max(0.0, 2*(ll-null))
            if statistic > best: best_i, best = i, statistic
        return best_i,float(best)
    split, statistic = scan(x)
    rng = np.random.default_rng(seed); rate = float(x.mean()); sims = np.empty(bootstrap_samples)
    for j in range(bootstrap_samples):
        sim = rng.poisson(rate, size=x.size); _, sims[j] = scan(sim)
    p = (1+int(np.sum(sims>=statistic)))/(bootstrap_samples+1)
    return {"change_index": int(split), "likelihood_ratio_statistic": statistic, "bootstrap_p_value": float(p), "pre_rate_per_pass": float(x[:split].mean()), "post_rate_per_pass": float(x[split:].mean()), "null_rate_per_pass": rate, "bootstrap_samples": bootstrap_samples, "seed": seed}


def compare_pass_counts(previous_counts: ArrayLike, current_counts: ArrayLike) -> dict[str, float | int]:
    prev = np.asarray(previous_counts, dtype=int).ravel(); curr = np.asarray(current_counts, dtype=int).ravel()
    if prev.size == 0 or curr.size == 0 or np.any(prev < 0) or np.any(curr < 0): raise ValueError("Counts must be nonempty and non-negative")
    before, after = int(prev.sum()), int(curr.sum())
    ratio = (after+0.5)/(before+0.5)
    return {"previous_count": before, "current_count": after, "difference": after-before, "smoothed_ratio": float(ratio)}
