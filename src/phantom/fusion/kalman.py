"""Constant-velocity Kalman filter in a local metric coordinate frame.

State order is [east_m, north_m, east_velocity_mps, north_velocity_mps].
Do not feed longitude/latitude degrees directly; project coordinates into a
suitable local metric CRS or use a geodesic/state representation instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import chi2

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class KalmanState:
    mean: FloatArray
    covariance: FloatArray


def cv_transition(dt_seconds: float) -> FloatArray:
    """Constant-velocity transition matrix for a non-negative time step."""
    if dt_seconds < 0:
        raise ValueError("dt_seconds must be non-negative")
    dt = float(dt_seconds)
    return np.array(
        [[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def cv_process_noise(dt_seconds: float, acceleration_sigma_mps2: float) -> FloatArray:
    """Continuous white-acceleration-style block process covariance approximation."""
    if dt_seconds < 0 or acceleration_sigma_mps2 < 0:
        raise ValueError("time step and acceleration sigma must be non-negative")
    dt = float(dt_seconds)
    q = float(acceleration_sigma_mps2) ** 2
    block = q * np.array([[dt**4 / 4.0, dt**3 / 2.0], [dt**3 / 2.0, dt**2]])
    Q = np.zeros((4, 4), dtype=np.float64)
    Q[np.ix_([0, 2], [0, 2])] = block
    Q[np.ix_([1, 3], [1, 3])] = block
    return Q


def predict_cv(state: KalmanState, dt_seconds: float, acceleration_sigma_mps2: float = 0.2) -> KalmanState:
    """Predict state mean/covariance over ``dt_seconds``."""
    mean = np.asarray(state.mean, dtype=np.float64).reshape(4)
    covariance = np.asarray(state.covariance, dtype=np.float64).reshape(4, 4)
    F = cv_transition(dt_seconds)
    Q = cv_process_noise(dt_seconds, acceleration_sigma_mps2)
    predicted_mean = F @ mean
    predicted_covariance = F @ covariance @ F.T + Q
    predicted_covariance = 0.5 * (predicted_covariance + predicted_covariance.T)
    return KalmanState(predicted_mean, predicted_covariance)


def update_position(
    state: KalmanState,
    measurement_xy_m: ArrayLike,
    measurement_covariance: ArrayLike,
) -> KalmanState:
    """Assimilate a 2-D position observation using the Joseph covariance form."""
    x = np.asarray(state.mean, dtype=np.float64).reshape(4)
    P = np.asarray(state.covariance, dtype=np.float64).reshape(4, 4)
    z = np.asarray(measurement_xy_m, dtype=np.float64).reshape(2)
    R = np.asarray(measurement_covariance, dtype=np.float64).reshape(2, 2)
    H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    S = H @ P @ H.T + R
    K = np.linalg.solve(S, H @ P).T
    innovation = z - H @ x
    updated_mean = x + K @ innovation
    I = np.eye(4)
    A = I - K @ H
    updated_covariance = A @ P @ A.T + K @ R @ K.T
    updated_covariance = 0.5 * (updated_covariance + updated_covariance.T)
    return KalmanState(updated_mean, updated_covariance)


def mahalanobis_squared(
    measurement_xy_m: ArrayLike,
    predicted_state: KalmanState,
    measurement_covariance: ArrayLike,
) -> float:
    """Squared innovation Mahalanobis distance for a position observation."""
    z = np.asarray(measurement_xy_m, dtype=np.float64).reshape(2)
    P = np.asarray(predicted_state.covariance, dtype=np.float64).reshape(4, 4)
    R = np.asarray(measurement_covariance, dtype=np.float64).reshape(2, 2)
    H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    residual = z - H @ np.asarray(predicted_state.mean, dtype=np.float64).reshape(4)
    S = H @ P @ H.T + R
    return float(residual.T @ np.linalg.solve(S, residual))


def gate_threshold(probability: float = 0.99, dimensions: int = 2) -> float:
    """Chi-square gate for a calibrated Gaussian innovation with given dimension."""
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must lie strictly between 0 and 1")
    if dimensions < 1:
        raise ValueError("dimensions must be >= 1")
    return float(chi2.ppf(probability, df=dimensions))
