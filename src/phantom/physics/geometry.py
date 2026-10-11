"""Compact range-Doppler geometry helpers; coordinates must use consistent units."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def slant_range_m(sensor_xyz_m: ArrayLike, target_xyz_m: ArrayLike) -> float:
    sensor = np.asarray(sensor_xyz_m, dtype=np.float64)
    target = np.asarray(target_xyz_m, dtype=np.float64)
    if sensor.shape != (3,) or target.shape != (3,):
        raise ValueError("sensor and target positions must be 3-vectors")
    return float(np.linalg.norm(target - sensor))


def doppler_centroid_hz(sensor_xyz_m: ArrayLike, sensor_velocity_m_s: ArrayLike, target_xyz_m: ArrayLike, wavelength_m: float) -> float:
    """Compute Doppler centroid from radial sensor velocity under a declared sign convention.

    The line-of-sight unit vector points from sensor to target. Positive
    sensor velocity towards the target yields a positive dot product. We use
    f_dc = -2 * (v_sensor · LOS) / wavelength. Product conventions may differ.
    """
    p = np.asarray(sensor_xyz_m, dtype=np.float64)
    v = np.asarray(sensor_velocity_m_s, dtype=np.float64)
    q = np.asarray(target_xyz_m, dtype=np.float64)
    if p.shape != (3,) or v.shape != (3,) or q.shape != (3,):
        raise ValueError("positions and velocity must be 3-vectors")
    if wavelength_m <= 0 or not np.isfinite(wavelength_m):
        raise ValueError("Wavelength must be positive")
    los = q - p
    norm = np.linalg.norm(los)
    if norm == 0:
        raise ValueError("Sensor and target positions cannot coincide")
    return float(-2.0 * np.dot(v, los / norm) / wavelength_m)


def target_range_doppler_residuals(sensor_xyz_m: ArrayLike, sensor_velocity_m_s: ArrayLike, target_xyz_m: ArrayLike, wavelength_m: float, observed_range_m: float, observed_doppler_hz: float) -> tuple[float, float]:
    """Return predicted-minus-observed slant range (m) and Doppler (Hz)."""
    p = np.asarray(sensor_xyz_m, dtype=np.float64)
    v = np.asarray(sensor_velocity_m_s, dtype=np.float64)
    q = np.asarray(target_xyz_m, dtype=np.float64)
    if p.shape != (3,) or v.shape != (3,) or q.shape != (3,):
        raise ValueError("positions and velocity must be 3-vectors")
    predicted_range = float(np.linalg.norm(q - p))
    predicted_doppler = doppler_centroid_hz(p, v, q, wavelength_m)
    return predicted_range - observed_range_m, predicted_doppler - observed_doppler_hz
