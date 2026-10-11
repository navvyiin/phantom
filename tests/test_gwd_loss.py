import pytest

torch = pytest.importorskip("torch")

from phantom.detection.gwd_loss import GaussianWassersteinBoxLoss


def test_gwd_is_zero_for_identical_boxes():
    boxes = torch.tensor([[10.0, 20.0, 12.0, 4.0, 0.3], [0.0, 0.0, 5.0, 5.0, 0.0]])
    loss = GaussianWassersteinBoxLoss(reduction="none")(boxes, boxes)
    assert torch.allclose(loss, torch.zeros_like(loss), atol=1e-5)


def test_gwd_is_symmetric_and_positive():
    pred = torch.tensor([[10.0, 20.0, 12.0, 4.0, 0.3]])
    target = torch.tensor([[12.0, 18.0, 10.0, 5.0, -0.2]])
    criterion = GaussianWassersteinBoxLoss()
    forward = criterion(pred, target)
    backward = criterion(target, pred)
    assert forward.item() > 0
    assert torch.allclose(forward, backward, atol=1e-5)


def test_gwd_has_finite_gradients():
    pred = torch.tensor([[10.0, 20.0, 12.0, 4.0, 0.3]], requires_grad=True)
    target = torch.tensor([[12.0, 18.0, 10.0, 5.0, -0.2]])
    loss = GaussianWassersteinBoxLoss()(pred, target)
    loss.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()


def test_gwd_rejects_wrong_shape():
    with pytest.raises(ValueError):
        GaussianWassersteinBoxLoss()(torch.zeros(3, 4), torch.zeros(3, 4))
