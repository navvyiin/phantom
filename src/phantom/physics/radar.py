"""Radar-equation, radiometric-conversion and target-motion utilities.

Conventions are explicit because product calibration annotation formats differ.
All powers are linear (not dB). The calibration function expects an amplitude
normalisation LUT A such that sigma0 = |DN|^2 / A^2, and thermal noise in sigma0
units. Confirm that convention against the specific SAFE product metadata.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

C0_M_S = 299_792_458.0
FloatArray = NDArray[np.float64]


def monostatic_received_power_w(
    transmit_power_w: float,
    transmit_gain_linear: float,
    receive_gain_linear: float,
    wavelength_m: float,
    rcs_m2: float,
    slant_range_m: float,
    system_loss_linear: float = 1.0,
) -> float:
    """Idealised monostatic radar equation, Pr = Pt Gt Gr λ² σ / ((4π)³ R⁴ L)."""
    vals = (transmit_power_w, transmit_gain_linear, receive_gain_linear, wavelength_m, rcs_m2, slant_range_m, system_loss_linear)
    if any(not np.isfinite(v) or v <= 0 for v in vals):
        raise ValueError("All radar-equation inputs must be finite and positive")
    return float(transmit_power_w * transmit_gain_linear * receive_gain_linear * wavelength_m**2 * rcs_m2 / ((4 * np.pi) ** 3 * slant_range_m**4 * system_loss_linear))


def calibrate_sigma0(
    dn_power: ArrayLike,
    calibration_amplitude_lut: ArrayLike,
    *,
    noise_sigma0: ArrayLike | float = 0.0,
    clip_negative: bool = True,
) -> FloatArray:
    """Convert detected power to sigma0 with an amplitude-factor calibration LUT.

    sigma0_uncorrected = DN power / A_sigma**2. Noise is subtracted only when
    the supplied noise LUT is already expressed in sigma0 power units.
    This is not a substitute for a product-specific SAFE calibration reader.
    """
    power = np.asarray(dn_power, dtype=np.float64)
    lut = np.asarray(calibration_amplitude_lut, dtype=np.float64)
    noise = np.asarray(noise_sigma0, dtype=np.float64)
    if np.any(~np.isfinite(power)) or np.any(power < 0):
        raise ValueError("dn_power must contain finite, non-negative linear power")
    if np.any(~np.isfinite(lut)) or np.any(lut <= 0):
        raise ValueError("calibration amplitude LUT must be finite and positive")
    if np.any(~np.isfinite(noise)) or np.any(noise < 0):
        raise ValueError("noise_sigma0 must be finite and non-negative")
    calibrated = power / np.square(lut) - noise
    return np.maximum(calibrated, 0.0) if clip_negative else calibrated


def sigma0_to_beta0(sigma0: ArrayLike, incidence_angle_rad: ArrayLike) -> FloatArray:
    """Convert sigma0 to beta0 under beta0 = sigma0 / sin(incidence angle)."""
    s = np.asarray(sigma0, dtype=np.float64)
    theta = np.asarray(incidence_angle_rad, dtype=np.float64)
    if np.any((theta <= 0) | (theta >= np.pi / 2)):
        raise ValueError("Incidence angles must lie in (0, π/2) radians")
    return s / np.sin(theta)


def sigma0_to_gamma0(sigma0: ArrayLike, incidence_angle_rad: ArrayLike) -> FloatArray:
    """Convert sigma0 to gamma0 under gamma0 = sigma0 / cos(incidence angle)."""
    s = np.asarray(sigma0, dtype=np.float64)
    theta = np.asarray(incidence_angle_rad, dtype=np.float64)
    if np.any((theta <= 0) | (theta >= np.pi / 2)):
        raise ValueError("Incidence angles must lie in (0, π/2) radians")
    return s / np.cos(theta)


def slant_range_resolution_m(bandwidth_hz: float) -> float:
    """Ideal slant-range resolution c/(2B), before window broadening."""
    if not np.isfinite(bandwidth_hz) or bandwidth_hz <= 0:
        raise ValueError("Bandwidth must be finite and positive")
    return C0_M_S / (2 * bandwidth_hz)


def ground_range_resolution_m(bandwidth_hz: float, incidence_angle_rad: float) -> float:
    """Flat-ground approximation: slant range resolution divided by sin(theta)."""
    if not 0 < incidence_angle_rad < np.pi / 2:
        raise ValueError("Incidence angle must lie in (0, π/2) radians")
    return slant_range_resolution_m(bandwidth_hz) / np.sin(incidence_angle_rad)


def stripmap_azimuth_resolution_m(physical_antenna_length_m: float) -> float:
    """Focused stripmap SAR approximation δ_az ≈ L_ant/2, under standard assumptions."""
    if not np.isfinite(physical_antenna_length_m) or physical_antenna_length_m <= 0:
        raise ValueError("Antenna length must be finite and positive")
    return physical_antenna_length_m / 2.0


def moving_target_azimuth_shift_m(slant_range_m: float, platform_speed_m_s: float, radial_velocity_m_s: float) -> float:
    """Approximate azimuth displacement Δx ≈ (R/V) v_r.

    Positive radial velocity is defined here as positive-away-from-radar; actual
    instrument/product sign convention must be verified before correcting data.
    """
    if not np.isfinite(slant_range_m) or slant_range_m <= 0:
        raise ValueError("Slant range must be finite and positive")
    if not np.isfinite(platform_speed_m_s) or platform_speed_m_s <= 0:
        raise ValueError("Platform speed must be finite and positive")
    if not np.isfinite(radial_velocity_m_s):
        raise ValueError("Radial velocity must be finite")
    return float(slant_range_m / platform_speed_m_s * radial_velocity_m_s)


def monostatic_doppler_shift_hz(radial_velocity_m_s: float, wavelength_m: float) -> float:
    """Two-way Doppler shift with away-from-radar radial velocity defined positive: -2vr/λ."""
    if not np.isfinite(radial_velocity_m_s) or not np.isfinite(wavelength_m) or wavelength_m <= 0:
        raise ValueError("Velocity must be finite and wavelength positive")
    return float(-2.0 * radial_velocity_m_s / wavelength_m)


def doppler_centroid_hz(relative_velocity_m_s: ArrayLike, line_of_sight_unit: ArrayLike, wavelength_m: float) -> float:
    """Compute geometric monostatic Doppler centroid from relative velocity.

    `line_of_sight_unit` points from radar to target. Positive range rate means
    increasing range, giving the convention f_D = -2 * range_rate / wavelength.
    Product-specific centroid annotations may include processor-specific terms.
    """
    velocity = np.asarray(relative_velocity_m_s, dtype=np.float64)
    los = np.asarray(line_of_sight_unit, dtype=np.float64)
    if velocity.shape != (3,) or los.shape != (3,) or np.any(~np.isfinite(velocity)) or np.any(~np.isfinite(los)):
        raise ValueError("Relative velocity and line-of-sight must be finite 3-vectors")
    norm = float(np.linalg.norm(los))
    if norm <= 0 or not np.isfinite(wavelength_m) or wavelength_m <= 0:
        raise ValueError("Line-of-sight must be nonzero and wavelength positive")
    range_rate = float(np.dot(velocity, los/norm))
    return float(-2.0*range_rate/wavelength_m)
