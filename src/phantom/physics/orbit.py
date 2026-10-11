"""Two-body Kepler propagation for validation against precise orbit products.

This intentionally simple model is not a replacement for the precise orbit
state vectors and Sentinel-1 geolocation annotations used operationally.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import numpy as np
from numpy.typing import ArrayLike, NDArray

MU_EARTH_M3_S2 = 3.986004418e14
OMEGA_EARTH_RAD_S = 7.2921150e-5
WGS84_A_M = 6378137.0
WGS84_F = 1 / 298.257223563


@dataclass(frozen=True)
class KeplerElements:
    semi_major_axis_m: float
    eccentricity: float
    inclination_rad: float
    raan_rad: float
    argument_of_perigee_rad: float
    mean_anomaly_rad_at_epoch: float
    epoch_utc: datetime


def _wrap_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def solve_kepler(mean_anomaly_rad: float, eccentricity: float, *, tolerance: float = 1e-12, max_iterations: int = 100) -> float:
    if not 0 <= eccentricity < 1:
        raise ValueError("Elliptic Kepler propagation requires 0 <= eccentricity < 1")
    M = (mean_anomaly_rad + np.pi) % (2 * np.pi) - np.pi
    E = M if eccentricity < 0.8 else np.pi
    for _ in range(max_iterations):
        delta = (E - eccentricity * np.sin(E) - M) / (1 - eccentricity * np.cos(E))
        E -= delta
        if abs(delta) < tolerance:
            return float(E)
    raise RuntimeError("Kepler equation solver did not converge")


def _rotation_matrix(raan: float, inc: float, argp: float) -> NDArray[np.float64]:
    cO, sO, ci, si, cw, sw = np.cos(raan), np.sin(raan), np.cos(inc), np.sin(inc), np.cos(argp), np.sin(argp)
    return np.array([
        [cO*cw - sO*sw*ci, -cO*sw - sO*cw*ci, sO*si],
        [sO*cw + cO*sw*ci, -sO*sw + cO*cw*ci, -cO*si],
        [sw*si, cw*si, ci],
    ], dtype=np.float64)


def gmst_angle_rad(dt_utc: datetime) -> float:
    """Approximate Greenwich mean sidereal angle for ECI-to-ECEF comparison."""
    dt = _wrap_utc(dt_utc)
    jd = dt.timestamp() / 86400.0 + 2440587.5
    T = (jd - 2451545.0) / 36525.0
    degrees = 280.46061837 + 360.98564736629 * (jd - 2451545.0) + 0.000387933 * T*T - T*T*T / 38710000.0
    return float(np.deg2rad(degrees % 360.0))


def eci_to_ecef(position_eci_m: ArrayLike, dt_utc: datetime) -> NDArray[np.float64]:
    p = np.asarray(position_eci_m, dtype=np.float64)
    if p.shape != (3,):
        raise ValueError("Position must be a 3-vector")
    theta = gmst_angle_rad(dt_utc)
    rot = np.array([[np.cos(theta), np.sin(theta), 0], [-np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    return rot @ p


def propagate_kepler(elements: KeplerElements, at_utc: datetime) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return (position_eci_m, velocity_eci_m_s, position_ecef_m) at time."""
    a, e = elements.semi_major_axis_m, elements.eccentricity
    if a <= 0 or not np.isfinite(a) or not 0 <= e < 1:
        raise ValueError("Invalid semi-major axis or eccentricity")
    t0 = _wrap_utc(elements.epoch_utc)
    t = _wrap_utc(at_utc)
    dt_s = (t - t0).total_seconds()
    n = np.sqrt(MU_EARTH_M3_S2 / a**3)
    M = elements.mean_anomaly_rad_at_epoch + n * dt_s
    E = solve_kepler(M, e)
    r = a * (1 - e * np.cos(E))
    x_pf = a * (np.cos(E) - e)
    y_pf = a * np.sqrt(1 - e*e) * np.sin(E)
    dE_dt = n / (1 - e * np.cos(E))
    vx_pf = -a * np.sin(E) * dE_dt
    vy_pf = a * np.sqrt(1 - e*e) * np.cos(E) * dE_dt
    R = _rotation_matrix(elements.raan_rad, elements.inclination_rad, elements.argument_of_perigee_rad)
    pos_eci = R @ np.array([x_pf, y_pf, 0.0])
    vel_eci = R @ np.array([vx_pf, vy_pf, 0.0])
    return pos_eci, vel_eci, eci_to_ecef(pos_eci, t)


def row_acquisition_time(row_index: int, row_count: int, start_utc: datetime, end_utc: datetime) -> datetime:
    """Linear timing fallback; per-line Sentinel metadata is preferred operationally."""
    if row_count < 2 or not 0 <= row_index < row_count:
        raise ValueError("row_count must be >=2 and row_index within scene")
    start, end = _wrap_utc(start_utc), _wrap_utc(end_utc)
    if end < start:
        raise ValueError("end_utc must not precede start_utc")
    frac = row_index / (row_count - 1)
    return start + timedelta(seconds=(end - start).total_seconds() * frac)


def orbit_residuals(predicted_xyz_m: ArrayLike, precise_xyz_m: ArrayLike) -> dict[str, float]:
    predicted = np.asarray(predicted_xyz_m, dtype=np.float64)
    precise = np.asarray(precise_xyz_m, dtype=np.float64)
    if predicted.shape != precise.shape or predicted.shape[-1] != 3:
        raise ValueError("Predicted and precise positions must have matching (...,3) shapes")
    errors = np.linalg.norm(predicted - precise, axis=-1)
    return {"rmse_m": float(np.sqrt(np.mean(errors**2))), "median_m": float(np.median(errors)), "p95_m": float(np.quantile(errors, .95)), "max_m": float(np.max(errors))}


def geodetic_to_ecef(latitude_rad: float, longitude_rad: float, height_m: float = 0.0) -> NDArray[np.float64]:
    """Convert WGS84 geodetic latitude/longitude/height to ECEF metres."""
    if not -np.pi/2 <= latitude_rad <= np.pi/2 or not -np.pi <= longitude_rad <= np.pi or not np.isfinite(height_m):
        raise ValueError("Invalid geodetic latitude, longitude or height")
    e2 = WGS84_F*(2-WGS84_F)
    sin_lat = np.sin(latitude_rad)
    N = WGS84_A_M / np.sqrt(1-e2*sin_lat*sin_lat)
    x = (N+height_m)*np.cos(latitude_rad)*np.cos(longitude_rad)
    y = (N+height_m)*np.cos(latitude_rad)*np.sin(longitude_rad)
    z = (N*(1-e2)+height_m)*sin_lat
    return np.array([x,y,z], dtype=np.float64)


def ecef_to_geodetic(position_ecef_m: ArrayLike) -> tuple[float, float, float]:
    """Convert ECEF metres to WGS84 geodetic (latitude rad, longitude rad, height m)."""
    xyz = np.asarray(position_ecef_m, dtype=np.float64)
    if xyz.shape != (3,) or np.any(~np.isfinite(xyz)):
        raise ValueError("ECEF position must be a finite 3-vector")
    x,y,z = xyz
    b = WGS84_A_M*(1-WGS84_F); e2=WGS84_F*(2-WGS84_F); ep2=(WGS84_A_M**2-b**2)/b**2
    p=np.hypot(x,y)
    if p < 1e-9:
        latitude=np.sign(z)*np.pi/2; longitude=0.0; height=abs(z)-b
        return float(latitude),float(longitude),float(height)
    theta=np.arctan2(z*WGS84_A_M,p*b)
    latitude=np.arctan2(z+ep2*b*np.sin(theta)**3,p-e2*WGS84_A_M*np.cos(theta)**3)
    longitude=np.arctan2(y,x)
    N=WGS84_A_M/np.sqrt(1-e2*np.sin(latitude)**2)
    height=p/np.cos(latitude)-N
    return float(latitude),float(longitude),float(height)
