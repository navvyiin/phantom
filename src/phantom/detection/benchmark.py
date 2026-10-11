"""Native-vs-ONNX inference benchmark harness; requires a trained compatible detector."""
from __future__ import annotations
import time
from pathlib import Path
from typing import Callable, Any
import numpy as np


def benchmark_predictor(predictor: Callable[[np.ndarray], Any], batches: list[np.ndarray], *, warmup: int = 3, repeats: int = 5) -> dict[str, float | int]:
    if not batches or warmup < 0 or repeats < 1: raise ValueError("batches, warmup>=0 and repeats>=1 are required")
    for _ in range(warmup):
        for batch in batches: predictor(batch)
    timings=[]
    for _ in range(repeats):
        start=time.perf_counter()
        for batch in batches: predictor(batch)
        timings.append(time.perf_counter()-start)
    total_images=sum(int(b.shape[0]) if b.ndim>=4 else 1 for b in batches)
    elapsed=float(np.median(timings))
    return {"median_total_seconds":elapsed,"p10_total_seconds":float(np.quantile(timings,.1)),"p90_total_seconds":float(np.quantile(timings,.9)),"images_per_second":total_images/elapsed if elapsed>0 else float("inf"),"images_per_repeat":total_images,"repeats":repeats,"warmup_repeats":warmup}


def export_ultralytics_onnx(weights_path: str | Path, *, imgsz: int = 1024, opset: int = 17, dynamic: bool = True) -> Path:
    """Export a trained Ultralytics model to ONNX; no claim of parity until compared."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover
        raise ImportError("ONNX export requires the ml extra") from exc
    path=Path(weights_path)
    if not path.exists(): raise FileNotFoundError(path)
    model=YOLO(str(path))
    exported=model.export(format="onnx",imgsz=imgsz,opset=opset,dynamic=dynamic)
    return Path(exported)
