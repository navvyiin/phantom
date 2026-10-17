
"""Ultralytics axis-aligned detection adapter for PHANTOM inference."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from phantom.detection.inference import DetectionCandidate, TileContext


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file, reading it in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class UltralyticsDetectionDetector:
    """Adapt an axis-aligned detection checkpoint to PHANTOM.

    Inputs are masked, calibrated linear-power SAR tiles. Valid
    intensities are stretched between their 1st and 99th percentiles
    and converted to three identical uint8 channels.

    This preprocessing is provisional and does not establish
    SAR-domain calibration or detection accuracy.
    """

    preprocessing_method = "linear_power_percentile_1_99_to_uint8_rgb"
    masked_pixel_fill_method = "median_scaled_valid_pixels"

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
        if imgsz < 32:
            raise ValueError("imgsz must be at least 32")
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
                    "YOLO detection inference requires Ultralytics. "
                    "Install a compatible ML environment before loading weights."
                ) from exc

            model = YOLO(str(checkpoint), task="detect")

        self._model = model
        self.model_version = f"ultralytics-detect:{self.weights}"

    def predict(
        self,
        image: np.ma.MaskedArray,
        *,
        band: str,
        tile: TileContext,
    ) -> Sequence[DetectionCandidate]:
        """Return tile-local candidates from linear-power input."""
        if band not in {"VV", "VH"}:
            raise ValueError("band must be VV or VH")

        masked = np.ma.asarray(image, dtype=np.float32)

        if masked.ndim != 2:
            raise ValueError("Expected a 2D single-band SAR tile")

        if masked.shape != (tile.height, tile.width):
            raise ValueError(
                "SAR image shape does not match TileContext dimensions: "
                f"image={masked.shape}, "
                f"tile={(tile.height, tile.width)}"
            )

        data = np.asarray(masked.filled(np.nan), dtype=np.float32)
        valid = np.isfinite(data)

        if not valid.any():
            return []

        if np.any(data[valid] <= 0):
            raise ValueError("Valid linear-power pixels must be positive")

        low, high = np.percentile(data[valid], [1.0, 99.0])

        if not np.isfinite(low) or not np.isfinite(high):
            raise ValueError("Invalid SAR intensity percentiles")

        scaled = np.zeros(data.shape, dtype=np.uint8)

        if high > low:
            normalized_valid = np.clip(
                (data[valid] - low) / (high - low),
                0.0,
                1.0,
            )
            scaled[valid] = np.rint(
                normalized_valid * 255.0
            ).astype(np.uint8)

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
        boxes_object = getattr(result, "boxes", None)

        if boxes_object is None:
            raise ValueError(
                "Checkpoint result has no axis-aligned boxes"
            )

        xywh = getattr(boxes_object, "xywh", None)
        confidences = getattr(boxes_object, "conf", None)
        classes = getattr(boxes_object, "cls", None)

        if xywh is None or confidences is None:
            raise ValueError(
                "Detection result is missing xywh or confidence values"
            )

        if hasattr(xywh, "cpu"):
            xywh = xywh.cpu().numpy()
        if hasattr(confidences, "cpu"):
            confidences = confidences.cpu().numpy()
        if classes is not None and hasattr(classes, "cpu"):
            classes = classes.cpu().numpy()

        xywh = np.asarray(xywh, dtype=float)
        confidences = np.asarray(
            confidences, dtype=float
        ).reshape(-1)

        if xywh.ndim != 2 or xywh.shape[1] < 4:
            raise ValueError(
                "Expected axis-aligned xywh rows with at least four values"
            )

        if xywh.shape[0] != confidences.size:
            raise ValueError(
                "Detection boxes and confidence lengths differ"
            )

        if classes is not None:
            classes = np.asarray(classes).reshape(-1)
            if classes.size != xywh.shape[0]:
                raise ValueError(
                    "Detection boxes and class lengths differ"
                )

        names = getattr(result, "names", {})
        candidates: list[DetectionCandidate] = []

        for index, row in enumerate(xywh):
            x, y, width, height = map(float, row[:4])
            score = float(confidences[index])

            if not np.isfinite(
                [x, y, width, height, score]
            ).all():
                raise ValueError(
                    "Model returned non-finite detection values"
                )

            if (
                not 0.0 <= score <= 1.0
                or width <= 0
                or height <= 0
            ):
                raise ValueError(
                    "Model returned invalid box dimensions or confidence"
                )

            if not (
                0 <= x < tile.width
                and 0 <= y < tile.height
            ):
                continue

            class_id = (
                int(classes[index])
                if classes is not None
                else 0
            )

            if isinstance(names, dict):
                class_name = str(
                    names.get(class_id, f"class_{class_id}")
                )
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
                    orientation_rad=None,
                    attributes={
                        "class_id": class_id,
                        "box_format": "axis_aligned_xywh",
                        "preprocessing": self.preprocessing_method,
                        "preprocessing_low_linear_power": float(low),
                        "preprocessing_high_linear_power": float(high),
                        "masked_pixel_fill": self.masked_pixel_fill_method,
                        "masked_pixel_fill_value_uint8": fill_value,
                    },
                )
            )

        return candidates
