"""Cell-averaging CFAR for intensity imagery under IID exponential clutter."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.ndimage import uniform_filter

FloatArray = NDArray[np.float64]


def ca_cfar_multiplier(n_training_cells: int, p_false_alarm: float) -> float:
    """Return alpha so CUT > alpha * training-cell mean has nominal Pfa.

    Assumes independent, single-look exponential intensity cells and a sum/mean
    of ``n_training_cells`` reference cells. Correlated or multilook clutter,
    heterogeneous windows and target contamination alter the achieved Pfa.
    """
    if n_training_cells < 1:
        raise ValueError("n_training_cells must be >= 1")
    if not 0.0 < p_false_alarm < 1.0:
        raise ValueError("p_false_alarm must lie strictly between 0 and 1")
    return float(n_training_cells * (p_false_alarm ** (-1.0 / n_training_cells) - 1.0))


def ca_cfar_2d(
    intensity: ArrayLike,
    *,
    guard_cells: int = 2,
    training_cells: int = 8,
    p_false_alarm: float = 1e-4,
) -> tuple[NDArray[np.bool_], FloatArray]:
    """Run rectangular-ring CA-CFAR and return (detections, threshold).

    Boundary pixels without a complete reference window are set to False and
    their threshold is NaN. ``training_cells`` is the ring thickness outside
    the square guard region. This transparent baseline is for calibrated power
    or intensity data, not display-scaled/log-compressed PNGs.
    """
    image = np.asarray(intensity, dtype=np.float64)
    if image.ndim != 2:
        raise ValueError("intensity must be a 2-D array")
    if not np.all(np.isfinite(image)) or np.any(image < 0):
        raise ValueError("intensity must contain finite non-negative values")
    if guard_cells < 0 or training_cells < 1:
        raise ValueError("guard_cells must be >= 0 and training_cells >= 1")

    outer_radius = guard_cells + training_cells
    outer_size = 2 * outer_radius + 1
    inner_size = 2 * guard_cells + 1
    n_outer = outer_size * outer_size
    n_inner = inner_size * inner_size
    n_train = n_outer - n_inner
    alpha = ca_cfar_multiplier(n_train, p_false_alarm)

    outer_sum = uniform_filter(image, size=outer_size, mode="constant", cval=0.0) * n_outer
    inner_sum = uniform_filter(image, size=inner_size, mode="constant", cval=0.0) * n_inner
    noise_mean = np.maximum((outer_sum - inner_sum) / n_train, 0.0)
    threshold = alpha * noise_mean

    border = outer_radius
    detections = np.zeros(image.shape, dtype=bool)
    valid_threshold = np.full(image.shape, np.nan, dtype=np.float64)
    if image.shape[0] > 2 * border and image.shape[1] > 2 * border:
        valid = np.s_[border:-border, border:-border]
        detections[valid] = image[valid] > threshold[valid]
        valid_threshold[valid] = threshold[valid]
    return detections, valid_threshold
