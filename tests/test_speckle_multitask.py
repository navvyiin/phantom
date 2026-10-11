import numpy as np
import pytest
from phantom.detection.speckle import multiplicative_gamma_speckle, log_ratio_channel, lee_filter, compose_physics_channels


def test_speckle_has_approximate_unit_mean_noise_and_shape_contracts():
    x=np.ones((400,400)); y=multiplicative_gamma_speckle(x,looks=4,seed=2)
    assert abs(y.mean()-1)<.02
    assert y.shape==x.shape
    np.testing.assert_allclose(log_ratio_channel(np.ones((3,3))*2,np.ones((3,3))),np.log(2),atol=1e-7)
    assert lee_filter(y,5).shape==y.shape
    channels=compose_physics_channels(x,incidence_angle_rad=np.full_like(x,.6),vh=x*.25,auxiliary=np.zeros_like(x),include_vh=True)
    assert channels.shape==(4,400,400)


def test_length_head_and_uncertainty_loss():
    torch=pytest.importorskip("torch")
    from phantom.detection.multitask import VesselLengthRegressionHead, heteroscedastic_log_length_loss, decode_length
    head=VesselLengthRegressionHead(16)
    features=torch.randn(8,16); log_mu,log_var=head(features)
    loss=heteroscedastic_log_length_loss(log_mu,log_var,torch.ones(8)*30)
    loss.backward()
    mean,var=decode_length(log_mu.detach(),log_var.detach())
    assert mean.shape==var.shape==(8,) and torch.all(mean>0) and torch.all(var>0)
