import numpy as np
import pytest

from phantom.uncertainty.conformal import conformal_quantile, regression_interval


def test_conformal_quantile_uses_finite_sample_correction():
    scores = np.arange(1, 10, dtype=float)
    assert conformal_quantile(scores, alpha=0.1) == 9.0
    assert np.isinf(conformal_quantile(scores, alpha=0.05))


def test_regression_interval_scales_radius():
    assert regression_interval(prediction=10.0, scale=2.0, quantile=1.5) == (7.0, 13.0)


def test_invalid_conformal_inputs_raise():
    with pytest.raises(ValueError):
        conformal_quantile([], alpha=0.1)
    with pytest.raises(ValueError):
        conformal_quantile([1.0, -1.0], alpha=0.1)


def test_infinite_score_is_not_silently_dropped():
    # With 9 scores at 90% coverage the corrected quantile is their maximum.
    scores = [0.1] * 8 + [float("inf")]
    assert np.isinf(conformal_quantile(scores, alpha=0.1))
