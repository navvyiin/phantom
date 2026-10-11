"""Kernel density, Getis-Ord Gi*, Moran's I and permutation inference."""
from __future__ import annotations
import numpy as np
from numpy.typing import ArrayLike


def gaussian_kde_surface(points_xy: ArrayLike, grid_x: ArrayLike, grid_y: ArrayLike, bandwidth_m: float) -> np.ndarray:
    """Gaussian KDE intensity surface in points per square metre on a regular grid."""
    pts = np.asarray(points_xy, dtype=float); gx = np.asarray(grid_x, dtype=float); gy = np.asarray(grid_y, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] == 0 or gx.ndim != 1 or gy.ndim != 1 or bandwidth_m <= 0:
        raise ValueError("points must be (n,2), grids 1-D, points nonempty and bandwidth positive")
    if np.any(~np.isfinite(pts)) or np.any(~np.isfinite(gx)) or np.any(~np.isfinite(gy)):
        raise ValueError("Inputs must be finite")
    xx, yy = np.meshgrid(gx, gy)
    grid = np.column_stack((xx.ravel(), yy.ravel()))
    out = np.zeros(grid.shape[0], dtype=float)
    norm = 1.0 / (2*np.pi*bandwidth_m**2)
    # Chunk over grid to bound memory on full-area surfaces.
    for start in range(0, grid.shape[0], 2048):
        delta = grid[start:start+2048,None,:] - pts[None,:,:]
        d2 = np.sum(delta*delta, axis=2)
        out[start:start+2048] = norm*np.exp(-0.5*d2/(bandwidth_m**2)).sum(axis=1)
    return out.reshape(gy.size, gx.size)


def morans_i(values: ArrayLike, weights: ArrayLike) -> float:
    """Global Moran's I for a non-negative or real-valued attribute and weight matrix."""
    x = np.asarray(values, dtype=float).ravel(); w = np.asarray(weights, dtype=float)
    if x.size < 3 or w.shape != (x.size,x.size) or np.any(~np.isfinite(x)) or np.any(~np.isfinite(w)) or np.any(w < 0):
        raise ValueError("Need >=3 finite values and a matching finite non-negative weight matrix")
    z = x-x.mean(); denom = float(z@z); s0 = float(w.sum())
    if denom <= 0 or s0 <= 0: raise ValueError("Moran's I undefined for constant values or zero weights")
    return float(x.size/s0 * (z @ w @ z)/denom)


def getis_ord_gistar(values: ArrayLike, weights: ArrayLike) -> np.ndarray:
    """Getis-Ord Gi* z score per unit; weight matrix should include self weights."""
    x = np.asarray(values, dtype=float).ravel(); w = np.asarray(weights, dtype=float)
    n = x.size
    if n < 3 or w.shape != (n,n) or np.any(~np.isfinite(x)) or np.any(~np.isfinite(w)) or np.any(w < 0):
        raise ValueError("Need >=3 finite values and a matching finite non-negative weight matrix")
    mean = x.mean(); s = float(np.sqrt(np.mean(x*x)-mean*mean))
    if s <= 0: raise ValueError("Gi* undefined for constant values")
    sw = w.sum(axis=1); sw2 = (w*w).sum(axis=1)
    numerator = w@x-mean*sw
    term = (n*sw2-sw*sw)/(n-1)
    if np.any(term <= 0): raise ValueError("Degenerate spatial weights")
    return numerator/(s*np.sqrt(term))


def permutation_morans_i(values: ArrayLike, weights: ArrayLike, *, permutations: int = 999, seed: int = 2026) -> dict[str, float]:
    x = np.asarray(values, dtype=float).ravel(); w = np.asarray(weights, dtype=float)
    observed = morans_i(x,w)
    if permutations < 99: raise ValueError("Use at least 99 permutations")
    rng = np.random.default_rng(seed)
    sims = np.asarray([morans_i(rng.permutation(x), w) for _ in range(permutations)])
    p = (1+np.sum(np.abs(sims)>=abs(observed)))/(permutations+1)
    return {"moran_i": observed, "permutation_p_value": float(p), "null_mean": float(sims.mean()), "null_std": float(sims.std(ddof=1)), "permutations": permutations, "seed": seed}


def permutation_gistar(values: ArrayLike, weights: ArrayLike, *, permutations: int = 999, seed: int = 2026) -> dict[str, np.ndarray]:
    x = np.asarray(values, dtype=float).ravel(); w = np.asarray(weights,dtype=float)
    observed = getis_ord_gistar(x,w)
    if permutations < 99: raise ValueError("Use at least 99 permutations")
    rng = np.random.default_rng(seed); sims = np.stack([getis_ord_gistar(rng.permutation(x),w) for _ in range(permutations)])
    p = (1+np.sum(np.abs(sims)>=np.abs(observed)[None,:],axis=0))/(permutations+1)
    return {"z_scores": observed, "two_sided_permutation_p_values": p, "permutations": np.asarray([permutations]), "seed": np.asarray([seed])}
