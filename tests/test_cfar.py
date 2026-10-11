import numpy as np

from phantom.detection.cfar import ca_cfar_2d, ca_cfar_multiplier


def test_ca_cfar_multiplier_is_positive_and_monotonic():
    low_pfa = ca_cfar_multiplier(32, 1e-4)
    high_pfa = ca_cfar_multiplier(32, 1e-2)
    assert low_pfa > high_pfa > 0


def test_ca_cfar_empirical_false_alarm_rate_matches_nominal():
    # A 1-D Monte Carlo check of the analytical IID exponential threshold law.
    rng = np.random.default_rng(42)
    n_train = 24
    pfa = 0.02
    n_trials = 250_000
    training = rng.exponential(scale=1.0, size=(n_trials, n_train))
    cut = rng.exponential(scale=1.0, size=n_trials)
    threshold = ca_cfar_multiplier(n_train, pfa) * training.mean(axis=1)
    empirical_pfa = np.mean(cut > threshold)
    # Approximate 5-sigma Monte Carlo tolerance with a little extra slack.
    tolerance = 5 * np.sqrt(pfa * (1 - pfa) / n_trials) + 0.001
    assert abs(empirical_pfa - pfa) < tolerance


def test_2d_detector_ignores_incomplete_borders():
    image = np.ones((40, 40), dtype=float)
    image[20, 20] = 100.0
    detections, threshold = ca_cfar_2d(
        image, guard_cells=1, training_cells=3, p_false_alarm=0.01
    )
    assert detections[20, 20]
    assert not np.any(detections[:4, :])
    assert np.isnan(threshold[:4, :]).all()
