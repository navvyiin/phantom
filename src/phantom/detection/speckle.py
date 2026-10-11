"""Speckle-aware SAR transforms and reproducible multiplicative augmentation."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import uniform_filter

FloatArray = NDArray[np.float64]


def multiplicative_gamma_speckle(image: ArrayLike, looks: float = 1.0, *, seed: int | None = None) -> FloatArray:
    """Apply mean-one Gamma speckle with variance 1/looks to linear intensity."""
    x = np.asarray(image, dtype=np.float64)
    if np.any(~np.isfinite(x)) or np.any(x < 0):
        raise ValueError("image must contain finite non-negative linear intensity")
    if not np.isfinite(looks) or looks <= 0:
        raise ValueError("looks must be finite and positive")
    rng = np.random.default_rng(seed)
    noise = rng.gamma(shape=looks, scale=1.0 / looks, size=x.shape)
    return x * noise


def log_ratio_channel(vv: ArrayLike, vh: ArrayLike, *, epsilon: float = 1e-8) -> FloatArray:
    """Compute log(VV+eps) − log(VH+eps); inputs must share shape and be linear power."""
    a, b = np.asarray(vv, dtype=np.float64), np.asarray(vh, dtype=np.float64)
    if a.shape != b.shape or epsilon <= 0:
        raise ValueError("VV/VH arrays must have matching shapes and epsilon > 0")
    if np.any(~np.isfinite(a)) or np.any(~np.isfinite(b)) or np.any(a < 0) or np.any(b < 0):
        raise ValueError("VV/VH must be finite and non-negative linear powers")
    return np.log(a + epsilon) - np.log(b + epsilon)


def lee_filter(image: ArrayLike, window_size: int = 5, *, noise_variance: float | None = None) -> FloatArray:
    """Basic Lee filter for intensity imagery using local mean/variance.

    This reference implementation is not a substitute for comparing several
    despeckling methods under target-preservation metrics.
    """
    x = np.asarray(image, dtype=np.float64)
    if x.ndim != 2 or np.any(~np.isfinite(x)) or np.any(x < 0):
        raise ValueError("image must be a finite non-negative 2-D intensity array")
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError("window_size must be an odd integer >=3")
    mean = uniform_filter(x, size=window_size, mode="reflect")
    mean_sq = uniform_filter(x*x, size=window_size, mode="reflect")
    var = np.maximum(mean_sq - mean*mean, 0.0)
    nv = float(np.median(var)) if noise_variance is None else float(noise_variance)
    if nv < 0 or not np.isfinite(nv):
        raise ValueError("noise_variance must be finite and non-negative")
    weight = np.maximum(var - nv, 0.0) / np.maximum(var, np.finfo(float).tiny)
    return mean + weight * (x - mean)


def compose_physics_channels(vv: ArrayLike, *, incidence_angle_rad: ArrayLike, vh: ArrayLike | None = None, auxiliary: ArrayLike | None = None, include_vh: bool = False, include_incidence: bool = True, include_auxiliary: bool = True) -> FloatArray:
    """Create model channels in the order VV, optional VH, incidence angle, auxiliary.

    The caller supplies normalised incidence angle and auxiliary/log-ratio channels
    on the same spatial grid. It is intentionally not normalised using test scenes.
    """
    base = np.asarray(vv, dtype=np.float32)
    if base.ndim != 2:
        raise ValueError("VV must be a 2-D image")
    channels = [base]
    if include_vh:
        if vh is None or np.asarray(vh).shape != base.shape:
            raise ValueError("include_vh=True requires a matching VH image")
        channels.append(np.asarray(vh, dtype=np.float32))
    if include_incidence:
        angle = np.asarray(incidence_angle_rad, dtype=np.float32)
        if angle.shape != base.shape or np.any(~np.isfinite(angle)):
            raise ValueError("incidence_angle_rad must be finite and match VV shape")
        channels.append(angle)
    if include_auxiliary:
        if auxiliary is not None:
            aux = np.asarray(auxiliary, dtype=np.float32)
            if aux.shape != base.shape or np.any(~np.isfinite(aux)):
                raise ValueError("auxiliary must be finite and match VV shape")
            channels.append(aux)
    return np.stack(channels, axis=0)
