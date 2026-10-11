import numpy as np

from phantom.statistics.clutter import compare_clutter_models, fit_clutter


def test_gamma_fit_recovers_plausible_parameters():
    rng = np.random.default_rng(7)
    sample = rng.gamma(shape=3.0, scale=2.0, size=30_000)
    fit = fit_clutter(sample, "gamma")
    assert fit.converged
    assert abs(fit.parameters["shape"] - 3.0) < 0.15
    assert abs(fit.parameters["scale"] - 2.0) < 0.15
    assert np.isfinite(fit.aic)


def test_compare_models_orders_by_aic():
    rng = np.random.default_rng(19)
    texture = rng.gamma(shape=1.8, scale=1.0 / 1.8, size=10_000)
    speckle = rng.exponential(scale=1.0, size=10_000)
    sample = texture * speckle
    fits = compare_clutter_models(sample)
    assert [fit.aic for fit in fits] == sorted(fit.aic for fit in fits)
    assert {fit.family for fit in fits} == {"gamma", "weibull", "k"}
    assert all(np.isfinite(fit.log_likelihood) for fit in fits)
    assert all(fit.converged for fit in fits)
    assert fits[0].family == "k"
