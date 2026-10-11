"""Curvilinear constant-turn-rate vessel motion model."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class CurvilinearState:
    """Planar state [x_m, y_m, speed_m_s, course_rad, turn_rate_rad_s]."""
    mean: NDArray[np.float64]
    covariance: NDArray[np.float64]
    timestamp_seconds: float

    def __post_init__(self) -> None:
        x = np.asarray(self.mean, dtype=float); P = np.asarray(self.covariance, dtype=float)
        if x.shape != (5,) or P.shape != (5,5):
            raise ValueError("mean must be (5,) and covariance (5,5)")
        if np.any(~np.isfinite(x)) or np.any(~np.isfinite(P)) or not np.allclose(P, P.T, atol=1e-8):
            raise ValueError("State must be finite with symmetric covariance")
        if self.timestamp_seconds < 0 or not np.isfinite(self.timestamp_seconds):
            raise ValueError("timestamp_seconds must be finite and non-negative")
        if x[2] < 0:
            raise ValueError("speed cannot be negative")


def curvilinear_transition(state_vector: ArrayLike, dt_seconds: float) -> NDArray[np.float64]:
    """Propagate constant-speed, constant-course-rate motion over dt."""
    x = np.asarray(state_vector, dtype=float)
    if x.shape != (5,) or np.any(~np.isfinite(x)) or not np.isfinite(dt_seconds) or dt_seconds < 0:
        raise ValueError("state must be finite shape (5,) and dt >=0")
    px, py, speed, heading, turn_rate = x
    new_heading = heading + turn_rate*dt_seconds
    if abs(turn_rate) < 1e-8:
        dx = speed*dt_seconds*np.cos(heading); dy = speed*dt_seconds*np.sin(heading)
    else:
        dx = speed/turn_rate*(np.sin(new_heading)-np.sin(heading))
        dy = speed/turn_rate*(-np.cos(new_heading)+np.cos(heading))
    return np.array([px+dx, py+dy, speed, new_heading, turn_rate], dtype=float)


def curvilinear_jacobian(state_vector: ArrayLike, dt_seconds: float, epsilon: float = 1e-5) -> NDArray[np.float64]:
    """Central finite-difference transition Jacobian for covariance prediction."""
    x = np.asarray(state_vector, dtype=float)
    if x.shape != (5,) or epsilon <= 0:
        raise ValueError("state must be (5,) and epsilon positive")
    jac = np.zeros((5,5), dtype=float)
    for j in range(5):
        delta = np.zeros(5); delta[j] = epsilon * max(1.0, abs(x[j]))
        jac[:,j] = (curvilinear_transition(x+delta, dt_seconds)-curvilinear_transition(x-delta, dt_seconds))/(2*delta[j])
    return jac


def predict_curvilinear(state: CurvilinearState, target_timestamp_seconds: float, process_noise: ArrayLike | None = None) -> CurvilinearState:
    dt = target_timestamp_seconds - state.timestamp_seconds
    if dt < 0:
        raise ValueError("Cannot predict backwards in time")
    F = curvilinear_jacobian(state.mean, dt)
    Q = np.zeros((5,5)) if process_noise is None else np.asarray(process_noise, dtype=float)
    if Q.shape != (5,5) or np.any(~np.isfinite(Q)):
        raise ValueError("process_noise must be a finite (5,5) matrix")
    P = F @ state.covariance @ F.T + Q*max(dt, 1.0)
    P = 0.5*(P+P.T)
    return CurvilinearState(curvilinear_transition(state.mean, dt), P, float(target_timestamp_seconds))
