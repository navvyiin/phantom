"""Reproducible Ultralytics oriented-box training entry point.

This trains the OBB detector. The length regression head is trained against ROI
feature/length pairs using `VesselLengthRegressionHead`; projects must document
how ROI features are exported from the selected model adapter.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import random
import numpy as np


def train_yolo_obb(data_yaml: str | Path, *, model_name: str = "yolo11s-obb.pt", epochs: int = 100, imgsz: int = 1024, batch: int = 8, seed: int = 2026, device: str | int = "0", project: str = "runs/phantom-obb", name: str = "baseline", **kwargs: Any) -> Any:
    """Train an Ultralytics OBB model with a fixed seed and recorded settings."""
    if epochs < 1 or imgsz < 64 or batch < 1:
        raise ValueError("epochs, batch and image size are invalid")
    data_path = Path(data_yaml)
    if not data_path.exists():
        raise FileNotFoundError(data_path)
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Training requires the ml extra and an appropriate PyTorch install") from exc
    model = YOLO(model_name)
    results = model.train(data=str(data_path), epochs=epochs, imgsz=imgsz, batch=batch, seed=seed, device=device, project=project, name=name, **kwargs)
    run_dir = Path(project) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "phantom_train_config.json").write_text(json.dumps({"data_yaml": str(data_path.resolve()), "model_name": model_name, "epochs": epochs, "imgsz": imgsz, "batch": batch, "seed": seed, "device": str(device), **kwargs}, indent=2), encoding="utf-8")
    return results
