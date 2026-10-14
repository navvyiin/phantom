"""Ultralytics YOLO oriented-box adapter for PHANTOM inference."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from phantom.detection.inference import (
    DetectionCandidate,
    TileContext,
)


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file, reading it in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

class UltralyticsOBBDetector:
    """Adapt an Ultralytics OBB checkpoint to PHANTOM's TileDetector protocol.

    The adapter expects linear-power SAR tiles with masked NoData pixels.
    The current implementation fills masked pixels using the median valid
    intensity, while preserving the valid-data distribution. This is an
    explicit preprocessing choice, not a claim that masked pixels contain
    measured background values.
    """

    def __init__(
        self,
        weights: str | Path,
        *,
        device: str = "cpu",
        imgsz: int = 1024,
        conf: float = 0.25,
        iou: float = 0.7,
        model: Any | None = None,
    ) -> None:
        if imgsz < 64:
            raise ValueError("imgsz must be at least 64")
        if not 0.0 <= conf <= 1.0:
            raise ValueError("conf must be in [0, 1]")
        if not 0.0 <= iou <= 1.0:
            raise ValueError("iou must be in [0, 1]")

        self.weights = str(weights)
        self.device = device
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou

        checkpoint = Path(weights)
        if model is None and not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

        self.checkpoint_sha256 = (
            _sha256_file(checkpoint) if checkpoint.is_file() else None
        )

        if model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise ImportError(
                    "YOLO OBB inference requires Ultralytics. "
                    "Install a compatible ML environment before loading weights."
                ) from exc
            model = YOLO(str(checkpoint), task="obb")

        self._model = model
        self.model_version = f"ultralytics-obb:{self.weights}"

    def predict(
        self,
        image: np.ma.MaskedArray,
        *,
        band: str,
        tile: TileContext,
    ) -> Sequence[DetectionCandidate]:
        """Return tile-local OBB candidates from a masked linear-power tile."""
        if band not in {"VV", "VH"}:
            raise ValueError("band must be VV or VH")

        masked = np.ma.asarray(image, dtype=np.float32)
        if masked.ndim != 2:
            raise ValueError("Expected a 2D single-band SAR tile")

        data = np.asarray(masked.filled(np.nan), dtype=np.float32)
        valid = np.isfinite(data)
        if not valid.any():
            return []
        if np.any(data[valid] <= 0):
            raise ValueError("Valid linear-power pixels must be positive")

        # Map valid linear-power values to an 8-bit image for a conventional
        # pretrained YOLO image backbone. Record this preprocessing for audit.
        # Percentiles are computed only from valid pixels.
        low, high = np.percentile(data[valid], [1.0, 99.0])
        if not np.isfinite(low) or not np.isfinite(high):
            raise ValueError("Invalid SAR intensity percentiles")
        # Scale only valid pixels: converting masked NaNs to uint8 first
        # can emit warnings and create invalid intermediate pixel values.
        scaled = np.zeros(data.shape, dtype=np.uint8)
        if high > low:
            normalized_valid = np.clip(
                (data[valid] - low) / (high - low), 0.0, 1.0
            )
            scaled[valid] = np.rint(normalized_valid * 255.0).astype(
                np.uint8
            )

        fill_value = int(np.median(scaled[valid]))
        scaled[~valid] = fill_value
        rgb = np.repeat(scaled[:, :, None], 3, axis=2)

        results = self._model.predict(
            source=rgb,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        obb = getattr(result, "obb", None)
        if obb is None:
            raise ValueError("Checkpoint result has no OBB predictions")

        if getattr(obb, "xywhr", None) is None or getattr(obb, "conf", None) is None:
            raise ValueError("OBB result is missing xywhr or confidence values")

        boxes = obb.xywhr
        confidences = obb.conf
        classes = getattr(obb, "cls", None)

        if hasattr(boxes, "cpu"):
            boxes = boxes.cpu().numpy()
        if hasattr(confidences, "cpu"):
            confidences = confidences.cpu().numpy()
        if classes is not None and hasattr(classes, "cpu"):
            classes = classes.cpu().numpy()

        boxes = np.asarray(boxes, dtype=float)
        confidences = np.asarray(confidences, dtype=float).reshape(-1)
        if boxes.ndim != 2 or boxes.shape[1] < 5:
            raise ValueError("Expected OBB xywhr rows with at least five values")
        if boxes.shape[0] != confidences.size:
            raise ValueError("OBB boxes and confidence lengths differ")
        if classes is not None:
            classes = np.asarray(classes).reshape(-1)
            if classes.size != boxes.shape[0]:
                raise ValueError("OBB boxes and class lengths differ")

        names = getattr(result, "names", {})
        candidates: list[DetectionCandidate] = []

        for index, row in enumerate(boxes):
            x, y, width, height, angle = map(float, row[:5])
            score = float(confidences[index])
            if not np.isfinite([x, y, width, height, angle, score]).all():
                raise ValueError("Model returned non-finite OBB values")
            if not 0.0 <= score <= 1.0 or width <= 0 or height <= 0:
                raise ValueError("Model returned invalid OBB dimensions or confidence")
            if not 0 <= x < tile.width or not 0 <= y < tile.height:
                continue

            class_id = int(classes[index]) if classes is not None else 0
            if isinstance(names, dict):
                class_name = str(names.get(class_id, f"class_{class_id}"))
            else:
                class_name = str(class_id)

            candidates.append(
                DetectionCandidate(
                    x_center=x,
                    y_center=y,
                    width=width,
                    height=height,
                    score_raw=score,
                    class_name=class_name,
                    orientation_rad=angle,
                    attributes={
                        "class_id": class_id,
                        "preprocessing": "linear_power_percentile_1_99_to_uint8_rgb",
                        "preprocessing_low_linear_power": float(low),
                        "preprocessing_high_linear_power": float(high),
                        "masked_pixel_fill": "median_scaled_valid_pixels",
                        "masked_pixel_fill_value_uint8": fill_value,
                    },
                )
            )

        return candidates
