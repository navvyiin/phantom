"""Train and validate the heteroscedastic vessel-length head on detector ROI features."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import random

import numpy as np


def train_length_regression_head(
    train_features: Any, train_lengths_m: Any, validation_features: Any, validation_lengths_m: Any,
    *, output_path: str | Path, epochs: int = 100, batch_size: int = 256,
    learning_rate: float = 1e-3, weight_decay: float = 1e-4,
    hidden_features: int = 128, dropout: float = 0.1, seed: int = 2026,
) -> dict[str, Any]:
    """Fit a length/aleatoric-variance head from saved OBB ROI feature vectors.

    The user-provided detector feature extractor must use scene-disjoint partitions
    and keep each feature row aligned with a valid positive length in metres. This
    trains the head using a heteroscedastic log-normal likelihood. It does not fake
    a back-propagation connection to detector layers; end-to-end fine-tuning depends
    on the detector-specific feature-extraction adapter.
    """
    try:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from phantom.detection.multitask import VesselLengthRegressionHead, heteroscedastic_log_length_loss, decode_length
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Length-head training requires the ml extra") from exc
    if epochs < 1 or batch_size < 1 or learning_rate <= 0 or weight_decay < 0:
        raise ValueError("Invalid optimiser/training settings")
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    x_train = torch.as_tensor(np.asarray(train_features), dtype=torch.float32)
    y_train = torch.as_tensor(np.asarray(train_lengths_m), dtype=torch.float32).reshape(-1)
    x_val = torch.as_tensor(np.asarray(validation_features), dtype=torch.float32)
    y_val = torch.as_tensor(np.asarray(validation_lengths_m), dtype=torch.float32).reshape(-1)
    if x_train.ndim != 2 or x_val.ndim != 2 or x_train.shape[1] != x_val.shape[1]:
        raise ValueError("Train/validation features must be matrices with equal feature dimensions")
    if x_train.shape[0] != y_train.numel() or x_val.shape[0] != y_val.numel():
        raise ValueError("One positive length target is required for every ROI feature row")
    if x_train.shape[0] < 2 or x_val.shape[0] < 2 or torch.any(y_train <= 0) or torch.any(y_val <= 0):
        raise ValueError("Need >=2 train/validation examples and positive lengths in metres")
    model = VesselLengthRegressionHead(x_train.shape[1], hidden_features, dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    history: list[dict[str, float]] = []
    best_val = float("inf")
    best_state = None
    for epoch in range(epochs):
        model.train()
        losses = []
        for features, lengths in loader:
            optimizer.zero_grad(set_to_none=True)
            log_length, log_variance = model(features)
            loss = heteroscedastic_log_length_loss(log_length, log_variance, lengths)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            mean_log, log_var = model(x_val)
            pred_m, variance_logspace = decode_length(mean_log, log_var)
            mae = torch.mean(torch.abs(pred_m-y_val)).item()
            rmse = torch.sqrt(torch.mean((pred_m-y_val)**2)).item()
            val_nll = float(heteroscedastic_log_length_loss(mean_log, log_var, y_val).item())
        history.append({"epoch": float(epoch+1), "train_nll": float(np.mean(losses)), "validation_nll": val_nll, "validation_mae_m": mae, "validation_rmse_m": rmse})
        if val_nll < best_val:
            best_val = val_nll
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("Length head training did not produce a valid checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred_log, log_var = model(x_val)
        prediction_m = torch.exp(pred_log)
        lower_m = torch.exp(pred_log-1.645*torch.exp(0.5*log_var))
        upper_m = torch.exp(pred_log+1.645*torch.exp(0.5*log_var))
        final_mae = float(torch.mean(torch.abs(prediction_m-y_val)).item())
        final_rmse = float(torch.sqrt(torch.mean((prediction_m-y_val)**2)).item())
        empirical_90_aleatoric_coverage = float(torch.mean(((y_val>=lower_m)&(y_val<=upper_m)).float()).item())
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "in_features": int(x_train.shape[1]), "hidden_features": hidden_features,
                "dropout": dropout, "length_unit": "metres", "seed": seed, "validation_mae_m": final_mae,
                "validation_rmse_m": final_rmse, "empirical_90pct_aleatoric_interval_coverage": empirical_90_aleatoric_coverage}, output)
    metrics_path = output.with_suffix(output.suffix+".metrics.json")
    metrics_path.write_text(json.dumps({"history": history, "best_validation_nll": best_val,
        "validation_mae_m": final_mae, "validation_rmse_m": final_rmse,
        "empirical_90pct_aleatoric_interval_coverage": empirical_90_aleatoric_coverage,
        "seed": seed, "length_unit": "metres", "training_rows": int(x_train.shape[0]),
        "validation_rows": int(x_val.shape[0])}, indent=2), encoding="utf-8")
    return {"checkpoint_path": str(output), "metrics_path": str(metrics_path), "history": history,
            "validation_mae_m": final_mae, "validation_rmse_m": final_rmse,
            "empirical_90pct_aleatoric_interval_coverage": empirical_90_aleatoric_coverage}
