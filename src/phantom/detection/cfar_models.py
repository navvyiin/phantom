"""OS-CFAR and K-distribution CFAR threshold calibration helpers."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq


def os_cfar_multiplier(n_training: int, rank: int, p_false_alarm: float) -> float:
    """Exact exponential-clutter OS-CFAR multiplier for kth-smallest reference cell.

    For exponential reference samples, X_(k) has a hypoexponential Laplace
    transform. P(X_CUT > alpha X_(k)) = prod(j/(j+alpha)) for
    j=n-k+1,...,n. Solve this expression against target Pfa.
    """
    if n_training < 1 or not 1 <= rank <= n_training:
        raise ValueError("Require n_training >= 1 and rank in [1, n_training]")
    if not 0 < p_false_alarm < 1:
        raise ValueError("p_false_alarm must lie in (0, 1)")
    js = np.arange(n_training - rank + 1, n_training + 1, dtype=np.float64)
    def objective(alpha: float) -> float:
        return float(np.sum(np.log(js) - np.log(js + alpha)) - np.log(p_false_alarm))
    return float(brentq(objective, 0.0, 1e12))


def k_cfar_multiplier(shape: float, p_false_alarm: float, *, n_training: int = 32, reference: str = "mean", rank: int | None = None, n_simulations: int = 500_000, seed: int = 2026) -> float:
    """Monte Carlo threshold for compound-Gaussian K intensity clutter.

    A K intensity sample is exponential speckle multiplied by gamma texture.
    The shape controls texture heterogeneity; scale cancels from the CUT/reference
    ratio. Save seed and number of simulations with reported threshold results.
    """
    if not np.isfinite(shape) or shape <= 0 or n_training < 1 or n_simulations < 10_000:
        raise ValueError("shape > 0, n_training >= 1 and n_simulations >= 10,000 are required")
    if not 0 < p_false_alarm < 1:
        raise ValueError("p_false_alarm must lie in (0, 1)")
    if reference not in {"mean", "order"}:
        raise ValueError("reference must be 'mean' or 'order'")
    if reference == "order" and (rank is None or not 1 <= rank <= n_training):
        raise ValueError("For reference='order', rank must be in [1, n_training]")
    rng = np.random.default_rng(seed)
    # Generate in chunks to avoid allocating a huge n_simulations x n_training array.
    ratios = np.empty(n_simulations, dtype=np.float64)
    chunk = min(25_000, n_simulations)
    for start in range(0, n_simulations, chunk):
        end = min(start + chunk, n_simulations); m = end - start
        cut = rng.exponential(size=m) * rng.gamma(shape, 1.0 / shape, size=m)
        train = rng.exponential(size=(m, n_training)) * rng.gamma(shape, 1.0 / shape, size=(m, n_training))
        ref = np.mean(train, axis=1) if reference == "mean" else np.partition(train, int(rank) - 1, axis=1)[:, int(rank) - 1]
        ratios[start:end] = cut / np.maximum(ref, np.finfo(float).tiny)
    # Higher empirical quantile estimates the multiplier. np.quantile method explicit.
    return float(np.quantile(ratios, 1.0 - p_false_alarm, method="higher"))


def os_cfar_2d(intensity: ArrayLike, *, window: int = 15, guard: int = 2, p_false_alarm: float = 1e-4, rank_fraction: float = 0.75) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Transparent small-chip OS-CFAR reference implementation.

    Uses sliding generic windows, removes square guard cells, then selects the
    configured order statistic. This is not optimised for huge scenes; tile it.
    """
    x = np.asarray(intensity, dtype=float)
    if x.ndim != 2 or np.any(~np.isfinite(x)) or np.any(x < 0):
        raise ValueError("intensity must be a finite non-negative 2-D array")
    if window < 3 or window % 2 == 0 or guard < 0 or guard >= window // 2:
        raise ValueError("window must be odd >=3 and guard valid")
    radius = window // 2
    offsets = [(dy, dx) for dy in range(-radius, radius+1) for dx in range(-radius, radius+1) if max(abs(dy), abs(dx)) > guard]
    n = len(offsets); rank = int(np.ceil(rank_fraction * n))
    if not 0 < rank <= n:
        raise ValueError("rank_fraction must imply an order statistic within reference set")
    alpha = os_cfar_multiplier(n, rank, p_false_alarm)
    threshold = np.full_like(x, np.nan, dtype=float)
    detect = np.zeros_like(x, dtype=bool)
    for y in range(radius, x.shape[0]-radius):
        for z in range(radius, x.shape[1]-radius):
            ref = np.array([x[y+dy, z+dx] for dy, dx in offsets])
            threshold[y,z] = alpha * np.partition(ref, rank-1)[rank-1]
            detect[y,z] = x[y,z] > threshold[y,z]
    return detect, threshold


def k_cfar_2d(intensity: ArrayLike, *, shape: float, guard: int = 2, training: int = 8, p_false_alarm: float = 1e-4, n_simulations: int = 500_000, seed: int = 2026) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """K-distribution CFAR using a compound-Gaussian fitted-shape multiplier."""
    x = np.asarray(intensity, dtype=float)
    if x.ndim != 2 or np.any(~np.isfinite(x)) or np.any(x < 0):
        raise ValueError("intensity must be a finite non-negative 2-D array")
    if guard < 0 or training < 1:
        raise ValueError("guard >=0 and training >=1 required")
    radius = guard + training
    outer = 2*radius + 1; inner = 2*guard + 1
    n_train = outer*outer - inner*inner
    alpha = k_cfar_multiplier(shape, p_false_alarm, n_training=n_train, n_simulations=n_simulations, seed=seed)
    # Local mean reference; calibrated multiplier is scale invariant for the model.
    from scipy.ndimage import uniform_filter
    outer_sum = uniform_filter(x, size=outer, mode="constant") * outer*outer
    inner_sum = uniform_filter(x, size=inner, mode="constant") * inner*inner
    mean_ref = np.maximum((outer_sum-inner_sum)/n_train, np.finfo(float).tiny)
    threshold = alpha*mean_ref
    valid = np.zeros_like(x, dtype=bool)
    if x.shape[0] > 2*radius and x.shape[1] > 2*radius:
        valid[radius:-radius, radius:-radius] = x[radius:-radius, radius:-radius] > threshold[radius:-radius, radius:-radius]
    threshold[:radius,:] = np.nan; threshold[-radius:,:] = np.nan
    threshold[:,:radius] = np.nan; threshold[:,-radius:] = np.nan
    return valid, threshold
