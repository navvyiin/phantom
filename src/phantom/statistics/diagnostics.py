"""Goodness-of-fit and plot data for fitted sea-clutter distributions."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import gamma, weibull_min
from phantom.statistics.clutter import ClutterFit


def qq_coordinates(samples: ArrayLike, fit: ClutterFit) -> tuple[np.ndarray, np.ndarray]:
    """Return theoretical and empirical quantiles for QQ plots."""
    x = np.asarray(samples, dtype=np.float64).ravel()
    x = x[np.isfinite(x) & (x > 0)]
    if x.size < 2:
        raise ValueError("At least two positive finite samples are required")
    probs = (np.arange(1, x.size + 1) - 0.5) / x.size
    if fit.family == "gamma":
        theoretical = gamma.ppf(probs, a=fit.parameters["shape"], scale=fit.parameters["scale"])
    elif fit.family == "weibull":
        theoretical = weibull_min.ppf(probs, c=fit.parameters["shape"], scale=fit.parameters["scale"])
    elif fit.family == "k":
        # The K CDF is evaluated by simulation because scipy has no universally
        # parameter-compatible K-intensity distribution implementation.
        shape, mean = fit.parameters["shape"], fit.parameters["mean"]
        rng = np.random.default_rng(12345)
        n = max(200_000, x.size * 20)
        sim = rng.exponential(size=n) * rng.gamma(shape, mean / shape, size=n)
        theoretical = np.quantile(sim, probs)
    else:
        raise ValueError(f"Unsupported family: {fit.family}")
    return np.asarray(theoretical), np.sort(x)


def plot_qq(samples: ArrayLike, fit: ClutterFit, output_path: str) -> None:
    """Save QQ plot; requires matplotlib from the ml extra."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("plot_qq requires matplotlib; install phantom-maritime-intelligence[ml]") from exc
    theo, empirical = qq_coordinates(samples, fit)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(theo, empirical, s=7, alpha=0.45)
    low, high = min(theo.min(), empirical.min()), max(theo.max(), empirical.max())
    ax.plot([low, high], [low, high], "k--", linewidth=1)
    ax.set(xlabel="Theoretical quantiles", ylabel="Empirical quantiles", title=f"QQ: {fit.family} clutter")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
