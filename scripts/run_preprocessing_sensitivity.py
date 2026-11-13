from __future__ import annotations

import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import rasterio
import torch
import ultralytics
from ultralytics import YOLO


ROOT = Path(r"D:\phantom_v2")
CROP = ROOT / "artifacts/validation/xview3_vv_labelled_crop_20261015/vv_labelled_crop_1024.tif"
CHECKPOINT = ROOT / "runs/phantom-detection/hrsid-smoke-1epoch/weights/best.pt"
OUT = ROOT / "artifacts/validation/xview3_preprocessing_sensitivity_20261015"

IMGSZ = 800
CONF = 0.01
IOU = 0.7
DEVICE = "cpu"
SEED = 2026


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def percentile_stretch(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Scale valid scalar values using their 1st and 99th percentiles."""
    finite = valid & np.isfinite(values)
    if not finite.any():
        raise ValueError("No finite valid pixels available for preprocessing.")

    lo, hi = np.percentile(values[finite].astype(np.float64), [1, 99])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        raise ValueError(f"Invalid stretch limits: p1={lo}, p99={hi}")

    scaled = np.zeros(values.shape, dtype=np.uint8)
    scaled_values = np.clip(
        (values[finite].astype(np.float64) - lo) / (hi - lo),
        0.0,
        1.0,
    )
    scaled[finite] = np.round(scaled_values * 255).astype(np.uint8)

    # Match the adapter's masked-pixel policy: fill invalid pixels with
    # the median of valid, already-scaled pixel values.
    fill = int(np.median(scaled[finite]))
    scaled[~finite] = fill
    return scaled


def summarize(values: list[float]) -> dict:
    a = np.asarray(values, dtype=np.float64)
    if not len(a):
        return {"count": 0}
    return {
        "count": int(len(a)),
        "min": float(a.min()),
        "p25": float(np.percentile(a, 25)),
        "median": float(np.median(a)),
        "p75": float(np.percentile(a, 75)),
        "p90": float(np.percentile(a, 90)),
        "max": float(a.max()),
        "mean": float(a.mean()),
    }


def main() -> None:
    if not CROP.is_file():
        raise FileNotFoundError(f"Crop not found: {CROP}")
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    OUT.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    with rasterio.open(CROP) as src:
        db = src.read(1).astype(np.float32)
        raster_mask = src.read_masks(1) > 0
        nodata = src.nodata
        if nodata is not None and np.isfinite(nodata):
            valid = raster_mask & (db != nodata)
        else:
            valid = raster_mask
        valid &= np.isfinite(db)

    if db.ndim != 2 or db.shape != (1024, 1024):
        raise ValueError(f"Expected a 1024x1024 crop, got {db.shape}")
    if not valid.any():
        raise ValueError("Crop contains no valid pixels.")

    # Variant 1: current adapter representation:
    # dB -> linear power -> p1/p99 stretch -> replicated RGB.
    linear = np.zeros(db.shape, dtype=np.float64)
    linear[valid] = np.power(10.0, db[valid].astype(np.float64) / 10.0)
    linear_valid = valid & np.isfinite(linear) & (linear > 0)
    rgb_linear = np.repeat(
        percentile_stretch(linear, linear_valid)[..., None], 3, axis=2
    )

    # Variant 2: direct dB percentile stretch -> replicated RGB.
    rgb_db = np.repeat(
        percentile_stretch(db, valid)[..., None], 3, axis=2
    )

    # Variant 3: same linear-power stretch, explicitly supplied as
    # three identical channels. This checks channel replication separately
    # in the experiment record, though it is numerically identical to V1.
    rgb_gray = np.repeat(
        percentile_stretch(linear, linear_valid)[..., None], 3, axis=2
    )

    variants = {
        "v1_linear_power_rgb": (
            rgb_linear,
            "dB converted to linear power, p1/p99 stretch, replicated RGB",
        ),
        "v2_db_direct_rgb": (
            rgb_db,
            "dB values directly stretched at p1/p99, replicated RGB",
        ),
        "v3_linear_replicated_gray": (
            rgb_gray,
            "linear-power stretch, one grayscale plane replicated to RGB",
        ),
    }

    # V1 and V3 are intentionally identical arrays. They are retained as
    # separately named records to make the design explicit; this experiment
    # cannot interpret any difference between them as a channel effect.
    model = YOLO(str(CHECKPOINT), task="detect")
    class_names = getattr(model, "names", {})

    all_summaries = []
    for name, (image, description) in variants.items():
        variant_dir = OUT / name
        variant_dir.mkdir(parents=True, exist_ok=True)

        started = time.perf_counter()
        results = model.predict(
            source=image,
            imgsz=IMGSZ,
            conf=CONF,
            iou=IOU,
            device=DEVICE,
            verbose=False,
            max_det=300,
        )
        elapsed = time.perf_counter() - started

        if not results:
            boxes = []
        else:
            result = results[0]
            if result.boxes is None:
                boxes = []
            else:
                xyxy = result.boxes.xyxy.detach().cpu().numpy()
                scores = result.boxes.conf.detach().cpu().numpy()
                classes = result.boxes.cls.detach().cpu().numpy().astype(int)
                boxes = []
                for j, (coords, score, cls_id) in enumerate(
                    zip(xyxy, scores, classes)
                ):
                    x1, y1, x2, y2 = map(float, coords)
                    boxes.append({
                        "index": j,
                        "x1_crop_px": x1,
                        "y1_crop_px": y1,
                        "x2_crop_px": x2,
                        "y2_crop_px": y2,
                        "x_center_crop_px": (x1 + x2) / 2,
                        "y_center_crop_px": (y1 + y2) / 2,
                        "width_crop_px": x2 - x1,
                        "height_crop_px": y2 - y1,
                        "area_crop_px2": max(0.0, x2 - x1) * max(0.0, y2 - y1),
                        "score_raw": float(score),
                        "class_id": int(cls_id),
                        "class_name": str(class_names.get(cls_id, cls_id)),
                    })

        csv_path = variant_dir / "predictions.csv"
        fields = [
            "index", "x1_crop_px", "y1_crop_px", "x2_crop_px", "y2_crop_px",
            "x_center_crop_px", "y_center_crop_px", "width_crop_px",
            "height_crop_px", "area_crop_px2", "score_raw", "class_id",
            "class_name",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(boxes)

        areas = [b["area_crop_px2"] for b in boxes]
        widths = [b["width_crop_px"] for b in boxes]
        heights = [b["height_crop_px"] for b in boxes]
        scores = [b["score_raw"] for b in boxes]

        summary = {
            "variant": name,
            "description": description,
            "checkpoint_sha256": sha256(CHECKPOINT),
            "crop_sha256": sha256(CROP),
            "imgsz": IMGSZ,
            "confidence_threshold": CONF,
            "nms_iou_threshold": IOU,
            "device": DEVICE,
            "prediction_count_after_ultralytics_nms": len(boxes),
            "inference_seconds": elapsed,
            "score_distribution": summarize(scores),
            "width_px_distribution": summarize(widths),
            "height_px_distribution": summarize(heights),
            "area_px2_distribution": summarize(areas),
            "area_over_2000_px2": sum(a > 2000 for a in areas),
            "area_over_5000_px2": sum(a > 5000 for a in areas),
            "width_over_80_px": sum(w > 80 for w in widths),
            "height_over_60_px": sum(h > 60 for h in heights),
            "predictions_csv": str(csv_path),
        }
        (variant_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        all_summaries.append(summary)

        print(f"\n=== {name} ===")
        print("Predictions:", len(boxes))
        print("Score median:", summary["score_distribution"].get("median"))
        print("Width median:", summary["width_px_distribution"].get("median"))
        print("Height median:", summary["height_px_distribution"].get("median"))
        print("Area median:", summary["area_px2_distribution"].get("median"))
        print("Areas > 2000 px²:", summary["area_over_2000_px2"])
        print("Areas > 5000 px²:", summary["area_over_5000_px2"])
        print("Runtime seconds:", round(elapsed, 3))

    run_manifest = {
        "experiment": "PHANTOM xView3 preprocessing sensitivity",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": sha256(CHECKPOINT),
        "crop": str(CROP),
        "crop_sha256": sha256(CROP),
        "crop_dimensions": list(db.shape),
        "valid_pixel_count": int(valid.sum()),
        "seed": SEED,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "settings": {
            "imgsz": IMGSZ,
            "confidence_threshold": CONF,
            "nms_iou_threshold": IOU,
            "device": DEVICE,
        },
        "important_limitations": [
            "The labelled crop was selected using reference annotations.",
            "Results are diagnostic, not an independent performance estimate.",
            "V1 and V3 are numerically identical replicated-RGB inputs; they are not an independent channel experiment.",
            "No preprocessing variant is validated without reproducing the training pipeline.",
            "Scores are uncalibrated detector scores, not vessel probabilities.",
        ],
        "variants": all_summaries,
    }
    (OUT / "experiment_manifest.json").write_text(
        json.dumps(run_manifest, indent=2), encoding="utf-8"
    )

    print("\nExperiment output:", OUT)
    print("Manifest:", OUT / "experiment_manifest.json")


if __name__ == "__main__":
    main()
