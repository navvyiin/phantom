"""Run a synthetic smoke-test of PHANTOM's numerical primitives.

This is a software demonstration only. It does not use real Sentinel-1 scenes
and its output must not be presented as maritime detection performance.
"""

from __future__ import annotations

import json

import numpy as np

from phantom.analytics.fdr import benjamini_hochberg
from phantom.detection.cfar import ca_cfar_2d, ca_cfar_multiplier
from phantom.fusion.association import associate_detections_to_tracks, dark_vessel_probability
from phantom.fusion.kalman import KalmanState, predict_cv, update_position
from phantom.statistics.clutter import compare_clutter_models
from phantom.uncertainty.conformal import conformal_quantile, regression_interval


def main() -> None:
    rng = np.random.default_rng(42)

    # Compare MLE/AIC models on synthetic compound-Gaussian K intensity.
    texture = rng.gamma(shape=1.8, scale=1.0 / 1.8, size=8_000)
    speckle = rng.exponential(scale=1.0, size=8_000)
    fits = compare_clutter_models(texture * speckle)

    # Create a null exponential image and inject bright point targets for a smoke test.
    image = rng.exponential(scale=1.0, size=(256, 256))
    injected_xy = [(70, 80), (140, 160), (210, 40)]
    for row, col in injected_xy:
        image[row, col] = 50.0
    detections, _ = ca_cfar_2d(
        image, guard_cells=2, training_cells=8, p_false_alarm=1e-3
    )

    # Analytic multiplier and empirical one-cell Monte Carlo check under IID exponential clutter.
    n_train, pfa = 32, 0.01
    multiplier = ca_cfar_multiplier(n_train, pfa)
    n_trials = 100_000
    ref = rng.exponential(size=(n_trials, n_train))
    cut = rng.exponential(size=n_trials)
    empirical_pfa = float(np.mean(cut > multiplier * ref.mean(axis=1)))

    # One CV Kalman prediction/update in local metres, then association with a detection.
    state = KalmanState(
        mean=np.array([1_000.0, 2_000.0, 4.0, -1.0]),
        covariance=np.diag([100.0, 100.0, 4.0, 4.0]),
    )
    predicted = predict_cv(state, 15.0, acceleration_sigma_mps2=0.1)
    updated = update_position(predicted, [1_065.0, 1_984.0], np.eye(2) * 25.0)
    fusion = associate_detections_to_tracks(
        detection_xy_m=np.array([[1_062.0, 1_986.0], [20_000.0, 20_000.0]]),
        detection_covariances_m2=np.repeat(np.eye(2)[None, :, :] * 16.0, 2, axis=0),
        predicted_tracks=[updated],
        clutter_spatial_density_per_m2=1e-8,
    )
    dark_p = dark_vessel_probability(
        calibrated_vessel_probability=0.9,
        prior_dark_probability=0.1,
        ais_coverage_reliability=0.9,
        has_ais_match=False,
    )

    # Conformal example: synthetic calibration errors, not a trained length model.
    calibration_scores = np.abs(rng.normal(loc=0.0, scale=1.0, size=199))
    q90 = conformal_quantile(calibration_scores, alpha=0.1)
    interval = regression_interval(prediction=75.0, scale=4.0, quantile=q90)

    # BH expects null p-values; values below are deliberately illustrative valid-form inputs.
    p_values = np.array([0.0005, 0.004, 0.02, 0.12, 0.8])
    bh_flags = benjamini_hochberg(p_values, q=0.05).tolist()

    result = {
        "warning": "Synthetic smoke test only. Not real-scene or model-performance evidence.",
        "clutter_mle_aic_order": [
            {
                "family": fit.family,
                "parameters": fit.parameters,
                "aic": round(fit.aic, 3),
                "converged": fit.converged,
            }
            for fit in fits
        ],
        "cfar": {
            "image_shape": list(image.shape),
            "target_pixels_injected": len(injected_xy),
            "pixels_flagged": int(detections.sum()),
            "n_training_cells": n_train,
            "target_pfa": pfa,
            "threshold_multiplier": round(multiplier, 6),
            "monte_carlo_empirical_pfa": round(empirical_pfa, 6),
        },
        "kalman_and_association": {
            "predicted_state": predicted.mean.tolist(),
            "updated_state": updated.mean.tolist(),
            "assignments_detection_track_probability": [list(item) for item in fusion.assignments],
            "unmatched_probabilities": fusion.unmatched_probabilities.tolist(),
            "illustrative_dark_candidate_probability": dark_p,
        },
        "conformal_demo": {"synthetic_length_prediction_m": 75.0, "interval_m": list(interval)},
        "bh_demo": {"illustrative_p_values": p_values.tolist(), "selected": bh_flags},
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
