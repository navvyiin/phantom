"""Differentiable Gaussian Wasserstein loss for oriented bounding boxes.

Boxes are [cx, cy, width, height, angle_radians]. Each rectangle is represented
by the Gaussian with the same centre and covariance R(theta) diag(w^2/12,
h^2/12) R(theta)^T. The code uses the closed-form 2-D Gaussian W2 distance,
not a rasterised overlap approximation.

PyTorch is an optional dependency; install the ``ml`` extra to use this module.
"""

from __future__ import annotations

try:
    import torch
    from torch import Tensor, nn
except ImportError as exc:  # pragma: no cover - exercised only without the ml extra
    raise ImportError("gwd_loss requires PyTorch; install phantom-maritime-intelligence[ml]") from exc


class GaussianWassersteinBoxLoss(nn.Module):
    """Gaussian 2-Wasserstein loss for paired oriented bounding boxes.

    Args:
        reduction: ``'none'`` returns one loss per box, ``'mean'`` or ``'sum'``
            aggregates the batch.
        eps: Small positive constant for numerical stability around zero boxes.
        squared: If true, return W2 squared. Otherwise return W2.

    Shapes: ``pred`` and ``target`` must be ``(N, 5)`` in compatible units.
    The angle is in radians. Width/height should be positive model outputs.
    """

    def __init__(self, reduction: str = "mean", eps: float = 1e-7, squared: bool = True) -> None:
        super().__init__()
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError("reduction must be 'none', 'mean', or 'sum'")
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.reduction = reduction
        self.eps = eps
        self.squared = squared

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        if pred.shape != target.shape or pred.ndim != 2 or pred.shape[1] != 5:
            raise ValueError("pred and target must have identical shape (N, 5)")
        if pred.device != target.device:
            raise ValueError("pred and target must be on the same device")

        pred_xy = pred[:, :2]
        target_xy = target[:, :2]
        pred_wh = pred[:, 2:4].clamp_min(self.eps)
        target_wh = target[:, 2:4].clamp_min(self.eps)
        pred_theta = pred[:, 4]
        target_theta = target[:, 4]

        # Eigenvalues of each rectangle's Gaussian covariance.
        a1 = pred_wh[:, 0].square() / 12.0
        b1 = pred_wh[:, 1].square() / 12.0
        a2 = target_wh[:, 0].square() / 12.0
        b2 = target_wh[:, 1].square() / 12.0

        delta = pred_theta - target_theta
        cos2 = torch.cos(delta).square()
        sin2 = torch.sin(delta).square()
        trace_cov_product = cos2 * (a1 * a2 + b1 * b2) + sin2 * (a1 * b2 + b1 * a2)
        det_product_sqrt = torch.sqrt((a1 * b1 * a2 * b2).clamp_min(self.eps * self.eps))
        trace_matrix_sqrt = torch.sqrt(
            (trace_cov_product + 2.0 * det_product_sqrt).clamp_min(self.eps * self.eps)
        )

        mean_term = (pred_xy - target_xy).square().sum(dim=1)
        covariance_term = a1 + b1 + a2 + b2 - 2.0 * trace_matrix_sqrt
        w2_squared = (mean_term + covariance_term).clamp_min(0.0)
        losses = w2_squared if self.squared else torch.sqrt(w2_squared + self.eps)

        if self.reduction == "mean":
            return losses.mean() if losses.numel() else losses.sum()
        if self.reduction == "sum":
            return losses.sum()
        return losses
