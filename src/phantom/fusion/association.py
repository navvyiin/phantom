"""Uncertainty-aware local association probabilities and one-to-one assignment.

This is an MVP association layer. It computes row-normalised association
probabilities using a Gaussian innovation likelihood and a clutter-intensity
term, then uses a Hungarian assignment with dummy unmatched choices. These
local probabilities are not exact joint JPDA marginals because competing
assignments are not summed over globally; that distinction must be retained in
reports and evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linear_sum_assignment

from phantom.fusion.kalman import KalmanState, gate_threshold

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class AssociationResult:
    """Local association probabilities and a one-to-one MAP-like assignment."""

    # Shape (number of detections, number of AIS tracks); rows plus unmatched sum to 1.
    track_probabilities: FloatArray
    unmatched_probabilities: FloatArray
    # Tuples are (detection_index, track_index, row-wise track probability).
    assignments: tuple[tuple[int, int, float], ...]
    # Squared Mahalanobis distances; inf means outside the gate.
    mahalanobis_squared: FloatArray


def associate_detections_to_tracks(
    detection_xy_m: ArrayLike,
    detection_covariances_m2: ArrayLike,
    predicted_tracks: list[KalmanState],
    *,
    gate_probability: float = 0.99,
    clutter_spatial_density_per_m2: float = 1e-8,
    track_prior_probability: float = 0.95,
) -> AssociationResult:
    """Associate SAR detections with already-predicted AIS states.

    Args:
        detection_xy_m: Detection positions in a suitable projected metric CRS.
        detection_covariances_m2: Per-detection 2x2 covariance matrices.
        predicted_tracks: Kalman states predicted to the SAR acquisition times.
            If acquisition times vary across detections, predict each track to
            each detection time before calling this function.
        gate_probability: Chi-square innovation gate probability (2 dimensions).
        clutter_spatial_density_per_m2: Local clutter/unmatched-detection
            intensity in m^-2, estimated from held-out data rather than guessed.
        track_prior_probability: Prior probability that a candidate AIS track is
            a real local association candidate, before its spatial likelihood.

    Notes:
        All coordinates and covariances must be expressed in compatible metric
        units. AIS geolocation covariance should be added to track covariance if
        it is not already represented in the Kalman state.
    """
    detections = np.asarray(detection_xy_m, dtype=np.float64)
    covariances = np.asarray(detection_covariances_m2, dtype=np.float64)
    if detections.ndim != 2 or detections.shape[1] != 2:
        raise ValueError("detection_xy_m must have shape (n_detections, 2)")
    n_detections = detections.shape[0]
    if covariances.shape != (n_detections, 2, 2):
        raise ValueError("detection_covariances_m2 must have shape (n_detections, 2, 2)")
    if not np.all(np.isfinite(detections)) or not np.all(np.isfinite(covariances)):
        raise ValueError("detection coordinates and covariances must be finite")
    if clutter_spatial_density_per_m2 <= 0 or not np.isfinite(clutter_spatial_density_per_m2):
        raise ValueError("clutter_spatial_density_per_m2 must be finite and positive")
    if not 0 < track_prior_probability <= 1:
        raise ValueError("track_prior_probability must lie in (0, 1]")

    n_tracks = len(predicted_tracks)
    d2_matrix = np.full((n_detections, n_tracks), np.inf, dtype=np.float64)
    log_likelihood = np.full((n_detections, n_tracks), -np.inf, dtype=np.float64)
    threshold = gate_threshold(gate_probability, dimensions=2)
    H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])

    for i, (z, R) in enumerate(zip(detections, covariances, strict=True)):
        if np.linalg.eigvalsh(0.5 * (R + R.T)).min() <= 0:
            raise ValueError(f"Detection covariance at index {i} must be positive definite")
        for j, track in enumerate(predicted_tracks):
            x = np.asarray(track.mean, dtype=np.float64).reshape(4)
            P = np.asarray(track.covariance, dtype=np.float64).reshape(4, 4)
            S = H @ P @ H.T + R
            sign, logdet = np.linalg.slogdet(S)
            if sign <= 0:
                continue
            residual = z - H @ x
            d2 = float(residual.T @ np.linalg.solve(S, residual))
            d2_matrix[i, j] = d2
            if d2 <= threshold:
                # 2-D Gaussian positional likelihood, including determinant normalisation.
                log_likelihood[i, j] = (
                    -np.log(2.0 * np.pi) - 0.5 * logdet - 0.5 * d2
                    + np.log(track_prior_probability)
                )

    probs = np.zeros((n_detections, n_tracks), dtype=np.float64)
    unmatched = np.ones(n_detections, dtype=np.float64)
    log_clutter = float(np.log(clutter_spatial_density_per_m2))
    for i in range(n_detections):
        valid = np.isfinite(log_likelihood[i])
        if not np.any(valid):
            continue
        all_log_weights = np.concatenate(([log_clutter], log_likelihood[i, valid]))
        peak = float(np.max(all_log_weights))
        weights = np.exp(all_log_weights - peak)
        weights /= weights.sum()
        unmatched[i] = weights[0]
        probs[i, valid] = weights[1:]

    # One dummy unmatched column per detection allows any detection to remain unmatched.
    n_columns = n_tracks + n_detections
    cost = np.full((n_detections, n_columns), 1e12, dtype=np.float64)
    eps = np.finfo(np.float64).tiny
    if n_tracks:
        valid_probs = probs > 0
        cost[:, :n_tracks][valid_probs] = -np.log(np.maximum(probs[valid_probs], eps))
    for i in range(n_detections):
        cost[i, n_tracks + i] = -np.log(max(unmatched[i], eps))
    row_indices, col_indices = linear_sum_assignment(cost)
    assignments: list[tuple[int, int, float]] = []
    for i, j in zip(row_indices, col_indices, strict=True):
        if j < n_tracks and probs[i, j] > 0 and cost[i, j] < 1e11:
            assignments.append((int(i), int(j), float(probs[i, j])))

    return AssociationResult(
        track_probabilities=probs,
        unmatched_probabilities=unmatched,
        assignments=tuple(assignments),
        mahalanobis_squared=d2_matrix,
    )


def dark_vessel_probability(
    *,
    calibrated_vessel_probability: float,
    prior_dark_probability: float,
    ais_coverage_reliability: float,
    has_ais_match: bool = False,
    false_match_probability: float = 0.01,
) -> float:
    """A transparent two-stage posterior for an unmatched SAR vessel candidate.

    Assumption: conditional on being a real vessel that is *not* dark, an AIS
    match would be available with probability ``ais_coverage_reliability``.
    For a dark vessel, a match is assumed unlikely in this simplified model.
    This function is a baseline requiring empirical calibration, not a universal
    maritime probability model.

    ``false_match_probability`` represents the probability of a plausible AIS
    match even when the candidate is dark (including association mistakes).
    The result is P(vessel candidate is real | SAR evidence) multiplied by
    P(dark | real vessel, AIS match status). The prior and reliability must be
    estimated/calibrated for the relevant region, time and receiver conditions.
    """
    p_vessel = calibrated_vessel_probability
    p_dark = prior_dark_probability
    q = ais_coverage_reliability
    for name, value in (
        ("calibrated_vessel_probability", p_vessel),
        ("prior_dark_probability", p_dark),
        ("ais_coverage_reliability", q),
        ("false_match_probability", false_match_probability),
    ):
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must lie in [0, 1]")

    if has_ais_match:
        numerator = p_dark * false_match_probability
        denominator = numerator + (1.0 - p_dark) * q
    else:
        numerator = p_dark * (1.0 - false_match_probability)
        denominator = numerator + (1.0 - p_dark) * (1.0 - q)
    conditional_dark = numerator / denominator if denominator > 0 else 0.0
    return float(p_vessel * conditional_dark)
