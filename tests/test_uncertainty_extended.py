import numpy as np
from phantom.uncertainty.calibration import softmax, fit_temperature, expected_calibration_error, calibration_metrics
from phantom.uncertainty.ensemble import regression_uncertainty_decomposition, classification_ensemble_uncertainty
from phantom.uncertainty.conformal import conformal_quantile, regression_interval


def test_temperature_scaling_and_reliability_metrics():
    logits=np.array([[5,0],[4,0],[0,3],[1,0],[3,0],[0,2]],float); labels=np.array([0,0,1,1,0,1])
    temperature=fit_temperature(logits,labels)
    assert temperature>0 and np.isfinite(temperature)
    probs=softmax(logits,temperature)
    ece,reliability=expected_calibration_error(probs,labels,n_bins=5)
    metrics=calibration_metrics(probs,labels)
    assert 0<=ece<=1 and 0<=metrics["brier"]<=2 and metrics["negative_log_likelihood"]>=0
    assert sum(reliability["count"])==len(labels)


def test_ensemble_uncertainty_decomposition():
    means=np.array([[1.,2.],[1.2,1.8],[.8,2.2]])
    variances=np.ones_like(means)*.25
    out=regression_uncertainty_decomposition(means,variances)
    np.testing.assert_allclose(out["aleatoric_variance"],[.25,.25])
    assert np.all(out["epistemic_variance"]>0)
    p=np.array([[[.9,.1],[.8,.2]],[[.6,.4],[.3,.7]],[[.7,.3],[.4,.6]]])
    c=classification_ensemble_uncertainty(p)
    assert c["epistemic_mutual_information"].shape==(2,)
    assert np.all(c["epistemic_mutual_information"]>=-1e-10)


def test_conformal_finite_sample_quantile_and_interval():
    scores=np.arange(1,101,dtype=float)
    q=conformal_quantile(scores,alpha=.1)
    assert q==91
    lo,hi=regression_interval(10,2,q/10)
    assert lo<10<hi
