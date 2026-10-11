"""Auxiliary trainable vessel-length head and heteroscedastic regression loss."""
from __future__ import annotations

try:
    import torch
    from torch import Tensor, nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    raise ImportError("multitask requires PyTorch; install phantom-maritime-intelligence[ml]") from exc


class VesselLengthRegressionHead(nn.Module):
    """Regress log vessel length and log aleatoric variance from pooled features.

    Attach to a detector's pooled ROI/OBB features. Length unit (typically metres)
    must be fixed and documented in the training metadata. Predicting log length
    keeps the implied positive length constraint explicit.
    """
    def __init__(self, in_features: int, hidden_features: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        if in_features < 1 or hidden_features < 1 or not 0 <= dropout < 1:
            raise ValueError("Invalid head dimensions or dropout")
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_features), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(hidden_features, hidden_features // 2 or 1),
            nn.ReLU(inplace=True), nn.Linear(hidden_features // 2 or 1, 2),
        )

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        out = self.net(features)
        log_length = out[..., 0]
        log_variance = torch.clamp(out[..., 1], min=-10.0, max=10.0)
        return log_length, log_variance


def heteroscedastic_log_length_loss(log_length_pred: Tensor, log_variance_pred: Tensor, length_m: Tensor) -> Tensor:
    """Gaussian NLL on log length, yielding an aleatoric variance estimate."""
    if log_length_pred.shape != log_variance_pred.shape or log_length_pred.shape != length_m.shape:
        raise ValueError("Predictions and length targets must have identical shapes")
    if torch.any(length_m <= 0):
        raise ValueError("Vessel length targets must be positive")
    target = torch.log(length_m)
    precision = torch.exp(-log_variance_pred)
    return torch.mean(0.5 * (log_variance_pred + precision * (target - log_length_pred) ** 2))


def decode_length(log_length: Tensor, log_variance: Tensor) -> tuple[Tensor, Tensor]:
    """Convert log-space outputs to length in metres and lognormal variance approximation."""
    mean = torch.exp(log_length)
    variance = torch.exp(log_variance)
    return mean, variance


def monte_carlo_dropout(module: nn.Module, inputs: Tensor, passes: int = 20) -> Tensor:
    """Return repeated stochastic forward passes; caller must interpret outputs."""
    if passes < 2:
        raise ValueError("At least two dropout passes are required")
    previous = module.training
    module.train(True)
    try:
        with torch.no_grad():
            outputs = torch.stack([module(inputs) for _ in range(passes)])
    finally:
        module.train(previous)
    return outputs
