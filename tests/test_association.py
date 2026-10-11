import numpy as np

from phantom.fusion.association import associate_detections_to_tracks, dark_vessel_probability
from phantom.fusion.kalman import KalmanState


def _track(x, y, variance=25.0):
    return KalmanState(
        mean=np.array([x, y, 0.0, 0.0]),
        covariance=np.diag([variance, variance, 1.0, 1.0]),
    )


def test_association_assigns_nearby_detection_and_leaves_far_one_unmatched():
    detections = np.array([[101.0, 100.0], [50_000.0, 50_000.0]])
    covariances = np.repeat(np.eye(2)[None, :, :] * 9.0, 2, axis=0)
    result = associate_detections_to_tracks(
        detections,
        covariances,
        [_track(100.0, 100.0)],
        clutter_spatial_density_per_m2=1e-8,
    )
    assert result.assignments[0][0:2] == (0, 0)
    assert result.unmatched_probabilities[0] < result.unmatched_probabilities[1]
    assert result.track_probabilities[1, 0] == 0.0


def test_dark_probability_increases_when_ais_coverage_is_better():
    low_coverage = dark_vessel_probability(
        calibrated_vessel_probability=0.9,
        prior_dark_probability=0.1,
        ais_coverage_reliability=0.2,
        has_ais_match=False,
    )
    high_coverage = dark_vessel_probability(
        calibrated_vessel_probability=0.9,
        prior_dark_probability=0.1,
        ais_coverage_reliability=0.95,
        has_ais_match=False,
    )
    assert high_coverage > low_coverage


def test_ais_match_reduces_dark_posterior_in_baseline():
    unmatched = dark_vessel_probability(
        calibrated_vessel_probability=0.9,
        prior_dark_probability=0.1,
        ais_coverage_reliability=0.95,
        has_ais_match=False,
    )
    matched = dark_vessel_probability(
        calibrated_vessel_probability=0.9,
        prior_dark_probability=0.1,
        ais_coverage_reliability=0.95,
        has_ais_match=True,
    )
    assert matched < unmatched
