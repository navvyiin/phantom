import numpy as np
from phantom.detection.cfar_models import os_cfar_multiplier, k_cfar_multiplier
from phantom.statistics.roc import binary_curves, area_under_curve, scene_detection_metrics


def test_os_cfar_exponential_false_alarm_simulation():
    rng=np.random.default_rng(41); n=12; rank=8; target_pfa=.03
    alpha=os_cfar_multiplier(n,rank,target_pfa)
    train=rng.exponential(size=(200_000,n)); cut=rng.exponential(size=200_000)
    ref=np.partition(train,rank-1,axis=1)[:,rank-1]
    achieved=np.mean(cut>alpha*ref)
    assert abs(achieved-target_pfa)<.003


def test_k_cfar_multiplier_is_finite_and_positive():
    alpha=k_cfar_multiplier(1.5,.05,n_training=8,n_simulations=30_000,seed=44)
    assert np.isfinite(alpha) and alpha>0


def test_roc_and_area_metrics():
    curves=binary_curves([0,0,1,1],[.1,.2,.8,.9])
    assert area_under_curve(curves["fpr"],curves["tpr"])>.99
    metrics=scene_detection_metrics(8,2,4,50)
    assert metrics["precision"]==.8 and metrics["recall"]==2/3
    assert metrics["false_alarms_per_100_km2"]==4
