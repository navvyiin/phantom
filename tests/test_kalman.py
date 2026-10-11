import numpy as np

from phantom.fusion.kalman import (
    KalmanState,
    gate_threshold,
    mahalanobis_squared,
    predict_cv,
    update_position,
)


def test_constant_velocity_prediction():
    state = KalmanState(
        mean=np.array([100.0, 200.0, 3.0, -2.0]),
        covariance=np.eye(4),
    )
    predicted = predict_cv(state, dt_seconds=10.0, acceleration_sigma_mps2=0.1)
    np.testing.assert_allclose(predicted.mean, [130.0, 180.0, 3.0, -2.0])
    np.testing.assert_allclose(predicted.covariance, predicted.covariance.T, atol=1e-12)
    assert np.linalg.eigvalsh(predicted.covariance).min() > 0


def test_update_reduces_position_uncertainty():
    state = KalmanState(mean=np.zeros(4), covariance=np.eye(4) * 10.0)
    updated = update_position(state, [2.0, -1.0], np.eye(2))
    assert np.trace(updated.covariance[:2, :2]) < np.trace(state.covariance[:2, :2])
    assert np.linalg.eigvalsh(updated.covariance).min() > -1e-10


def test_mahalanobis_gate():
    state = KalmanState(mean=np.zeros(4), covariance=np.eye(4))
    covariance = np.eye(2)
    d2 = mahalanobis_squared([0.5, 0.5], state, covariance)
    assert d2 < gate_threshold(0.99)
    assert mahalanobis_squared([100.0, 100.0], state, covariance) > gate_threshold(0.99)
