"""Ensemble/MC-dropout uncertainty decomposition helpers."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def regression_uncertainty_decomposition(means: ArrayLike, aleatoric_variances: ArrayLike) -> dict[str, np.ndarray]:
    """Apply Var(Y|x) = E[Var(Y|x,model)] + Var(E[Y|x,model]).

    First axis indexes ensemble members or MC-dropout passes. Remaining axes are
    the prediction shape. Variances must be in the same output units as means.
    """
    mu = np.asarray(means, dtype=float); var = np.asarray(aleatoric_variances, dtype=float)
    if mu.shape != var.shape or mu.ndim < 1 or mu.shape[0] < 2:
        raise ValueError("means and variances must match and have >=2 ensemble members")
    if np.any(~np.isfinite(mu)) or np.any(~np.isfinite(var)) or np.any(var < 0):
        raise ValueError("Means must be finite and variances finite/non-negative")
    epistemic = np.var(mu, axis=0, ddof=1)
    aleatoric = np.mean(var, axis=0)
    return {"mean_prediction": np.mean(mu, axis=0), "aleatoric_variance": aleatoric, "epistemic_variance": epistemic, "total_predictive_variance": aleatoric + epistemic}


def classification_ensemble_uncertainty(probabilities: ArrayLike) -> dict[str, np.ndarray]:
    """Return predictive entropy, expected entropy, and mutual information."""
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 3 or p.shape[0] < 2 or np.any(~np.isfinite(p)) or np.any(p < 0):
        raise ValueError("probabilities must be (members, samples, classes), finite and non-negative")
    sums = p.sum(axis=2, keepdims=True)
    if np.any(sums <= 0):
        raise ValueError("Each member/sample must have positive probability mass")
    p = p / sums
    mean_p = p.mean(axis=0)
    eps = np.finfo(float).tiny
    entropy = lambda q: -np.sum(q * np.log(np.maximum(q, eps)), axis=-1)
    predictive_entropy = entropy(mean_p)
    expected_entropy = entropy(p).mean(axis=0)
    return {"mean_probabilities": mean_p, "predictive_entropy": predictive_entropy, "expected_entropy": expected_entropy, "epistemic_mutual_information": predictive_entropy - expected_entropy}
