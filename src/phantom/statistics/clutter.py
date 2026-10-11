"""MLE fitting and information-criterion comparison for SAR intensity clutter.

All models here parameterise *intensity* (non-negative power), not amplitude.
The K model is a compound-Gaussian model: exponential speckle multiplied by
Gamma-distributed texture. Its mean parameter is the mean intensity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.special import gammaln, kve
from scipy.stats import gamma, weibull_min

Family = Literal["gamma", "weibull", "k"]
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ClutterFit:
    family: Family
    parameters: dict[str, float]
    n_observations: int
    log_likelihood: float
    n_parameters: int
    aic: float
    converged: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _validated_intensity(samples: ArrayLike) -> FloatArray:
    x = np.asarray(samples, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if x.size < 20:
        raise ValueError("At least 20 finite intensity samples are required for fitting.")
    if np.any(x < 0):
        raise ValueError("Intensity values must be non-negative.")
    # Exact zeros can occur after quantisation. Exclude them from continuous density fits.
    x = x[x > 0]
    if x.size < 20:
        raise ValueError("At least 20 strictly positive samples are required for fitting.")
    return x


def _k_logpdf(x: FloatArray, shape: float, mean: float) -> FloatArray:
    """Log PDF for Z = X*Y, X~Exponential(mean=1), Y~Gamma(shape, scale=mean/shape)."""
    if shape <= 0.0 or mean <= 0.0:
        return np.full_like(x, -np.inf)
    arg = 2.0 * np.sqrt(shape * x / mean)
    # kve(v, z) = exp(z) * K_v(z), improving stability for moderate/large z.
    scaled_bessel = kve(abs(shape - 1.0), arg)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        log_bessel = np.log(scaled_bessel) - arg
        result = (
            np.log(2.0)
            + 0.5 * (shape + 1.0) * np.log(shape / mean)
            + 0.5 * (shape - 1.0) * np.log(x)
            + log_bessel
            - gammaln(shape)
        )
    return np.where(np.isfinite(result), result, -np.inf)


def fit_clutter(samples: ArrayLike, family: Family) -> ClutterFit:
    """Fit one intensity distribution by maximum likelihood and return AIC.

    AIC = 2k - 2 log(L). Lower AIC is preferred only among models fitted to the
    same observations. Spatially correlated pixels reduce the effective sample
    size, so AIC is a model-comparison aid rather than proof of physical truth.
    """
    x = _validated_intensity(samples)
    n = int(x.size)

    if family == "gamma":
        shape, _loc, scale = gamma.fit(x, floc=0.0)
        ll = float(np.sum(gamma.logpdf(x, a=shape, loc=0.0, scale=scale)))
        params = {"shape": float(shape), "scale": float(scale)}
        k = 2
        converged = bool(np.isfinite(ll) and shape > 0 and scale > 0)
    elif family == "weibull":
        shape, _loc, scale = weibull_min.fit(x, floc=0.0)
        ll = float(np.sum(weibull_min.logpdf(x, c=shape, loc=0.0, scale=scale)))
        params = {"shape": float(shape), "scale": float(scale)}
        k = 2
        converged = bool(np.isfinite(ll) and shape > 0 and scale > 0)
    elif family == "k":
        mean0 = float(np.mean(x))
        variance = float(np.var(x))
        # Compound-Gaussian moment estimate: shape approximately mean^2/(var-mean^2).
        # Use a safe start and let MLE refine it.
        cv2 = variance / max(mean0 * mean0, np.finfo(float).tiny)
        shape0 = float(np.clip(2.0 / max(cv2 - 1.0, 0.05), 0.05, 100.0))

        def objective(log_params: FloatArray) -> float:
            shape_v, mean_v = np.exp(log_params)
            logp = _k_logpdf(x, float(shape_v), float(mean_v))
            if not np.all(np.isfinite(logp)):
                return 1e100
            return float(-np.sum(logp))

        result = minimize(
            objective,
            x0=np.log([shape0, mean0]),
            method="L-BFGS-B",
            bounds=[(np.log(1e-3), np.log(1e4)), (np.log(np.finfo(float).tiny), np.log(1e100))],
        )
        shape_v, mean_v = np.exp(result.x)
        ll = float(-objective(result.x))
        params = {"shape": float(shape_v), "mean": float(mean_v)}
        k = 2
        converged = bool(result.success and np.isfinite(ll))
    else:
        raise ValueError(f"Unsupported clutter family: {family!r}")

    if not np.isfinite(ll):
        raise RuntimeError(f"Maximum-likelihood fit for {family} returned a non-finite likelihood.")
    return ClutterFit(
        family=family,
        parameters=params,
        n_observations=n,
        log_likelihood=ll,
        n_parameters=k,
        aic=float(2 * k - 2 * ll),
        converged=converged,
    )


def compare_clutter_models(samples: ArrayLike) -> list[ClutterFit]:
    """Fit Gamma, Weibull and K models, ordered by ascending AIC."""
    fits = [fit_clutter(samples, family) for family in ("gamma", "weibull", "k")]
    return sorted(fits, key=lambda fit: fit.aic)
