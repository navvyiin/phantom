import numpy as np
from phantom.fusion.motion import CurvilinearState, curvilinear_transition, predict_curvilinear
from phantom.fusion.poisson import estimate_homogeneous_intensity, poisson_count_pvalue, point_process_log_likelihood, local_count_anomalies
from phantom.fusion.simulation import simulate_dark_vessel_flags


def test_curvilinear_straight_motion_and_covariance_prediction():
    state=np.array([0.,0.,10.,0.,0.])
    predicted=curvilinear_transition(state,5)
    np.testing.assert_allclose(predicted,[50,0,10,0,0],atol=1e-8)
    curved=curvilinear_transition(np.array([0.,0.,10.,0.,.1]),5)
    assert curved[1]>0 and curved[3]>.4
    s=CurvilinearState(state,np.eye(5),0.)
    p=predict_curvilinear(s,5.)
    assert p.timestamp_seconds==5 and np.linalg.eigvalsh(p.covariance).min()>-1e-8


def test_poisson_point_process_and_anomaly_signals():
    assert estimate_homogeneous_intensity(100,20)==5
    assert poisson_count_pvalue(20,2)<1e-8
    ll=point_process_log_likelihood([2,10],[1,4],[1,2])
    assert np.isfinite(ll)
    out=local_count_anomalies([0,0,20],[2,2,2])
    assert out["p_values"][2]<out["p_values"][0]
    assert out["q_values"].shape==(3,)


def test_dark_vessel_injection_simulator_returns_metrics():
    out=simulate_dark_vessel_flags(n_vessels=2000,seed=12)
    for key in ("precision","recall","f1"):
        assert 0<=out[key]<=1
    assert out["n_detected_true_vessels"]>0
