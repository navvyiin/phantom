import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.detect import predict as detect_predict

ROOT = Path(r"D:\phantom_v2")
CROP = ROOT / "artifacts" / "validation" / "xview3_vv_labelled_crop_20261015" / "vv_labelled_crop_1024.tif"
WEIGHTS = ROOT / "runs" / "phantom-detection" / "hrsid-smoke-1epoch" / "weights" / "best.pt"
OUT_DIR = ROOT / "artifacts" / "validation" / "xview3_vv_labelled_crop_inference_20261015" / "pre_nms_audit"

IMGSZ = 800
CONF = 0.01
IOU = 0.7
DEVICE = "cpu"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_rgb():
    with rasterio.open(CROP) as src:
        raw = src.read(1, masked=True).astype(np.float32)
        nodata = src.nodata
        tags = src.tags()

    db = np.asarray(raw.filled(np.nan), dtype=np.float32)
    valid = (~np.ma.getmaskarray(raw)) & np.isfinite(db)

    if nodata is not None:
        valid &= db != float(nodata)

    if not valid.any():
        raise ValueError("Crop contains no valid dB pixels")

    # Convert dB to linear power before the adapter's percentile scaling.
    linear = np.full(db.shape, np.nan, dtype=np.float32)
    linear[valid] = np.power(10.0, db[valid] / 10.0)

    valid &= np.isfinite(linear) & (linear > 0)
    if not valid.any():
        raise ValueError("No positive finite linear-power pixels remain")

    values = linear[valid]
    low, high = np.percentile(values, [1.0, 99.0])
    scaled = np.zeros(linear.shape, dtype=np.uint8)

    if high > low:
        normalized = np.clip(
            (linear[valid] - low) / (high - low), 0.0, 1.0
        )
        scaled[valid] = np.rint(normalized * 255.0).astype(np.uint8)

    fill_value = int(np.median(scaled[valid]))
    scaled[~valid] = fill_value
    rgb = np.repeat(scaled[:, :, None], 3, axis=2)

    return rgb, {
        "source_raster_tags": tags,
        "source_nodata": nodata,
        "valid_pixel_count": int(valid.sum()),
        "source_dB_percentiles": {
            "p1": float(np.percentile(db[valid], 1)),
            "p50": float(np.percentile(db[valid], 50)),
            "p99": float(np.percentile(db[valid], 99)),
        },
        "linear_power_percentiles": {
            "p1": float(low),
            "p99": float(high),
        },
        "masked_pixel_fill_uint8": fill_value,
        "preprocessing": "dB_to_linear_power_then_percentile_1_99_to_uint8_rgb",
    }


def tensor_summary(value):
    if isinstance(value, (tuple, list)):
        return {
            "container_type": type(value).__name__,
            "items": [tensor_summary(item) for item in value],
        }

    if not torch.is_tensor(value):
        return {"type": type(value).__name__, "repr": repr(value)[:300]}

    arr = value.detach().float().cpu().numpy()
    finite = np.isfinite(arr)
    result = {
        "shape": list(arr.shape),
        "dtype": str(value.dtype),
        "finite_fraction": float(finite.mean()) if arr.size else 1.0,
    }
    if arr.size and finite.any():
        vals = arr[finite]
        result.update({
            "value_min": float(vals.min()),
            "value_max": float(vals.max()),
            "value_mean": float(vals.mean()),
        })
    return result


def main():
    for path in (CROP, WEIGHTS):
        if not path.is_file():
            raise FileNotFoundError(path)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rgb, preprocessing = prepare_rgb()

    model = YOLO(str(WEIGHTS), task="detect")
    model.to(DEVICE)

    # Initialize the standard predictor using the intended settings.
    model.predict(
        source=rgb,
        imgsz=IMGSZ,
        conf=CONF,
        iou=IOU,
        device=DEVICE,
        verbose=False,
    )

    predictor = model.predictor
    if predictor is None:
        raise RuntimeError("Ultralytics did not initialize a predictor")

    original_postprocess = predictor.postprocess
    capture = {}

    def capture_postprocess(preds, img, orig_imgs, **kwargs):
        capture["raw_tensor"] = tensor_summary(preds)
        # Preserve the installed version's standard postprocessing.
        return original_postprocess(preds, img, orig_imgs, **kwargs)

    predictor.postprocess = capture_postprocess
    try:
        results = model.predict(
            source=rgb,
            imgsz=IMGSZ,
            conf=CONF,
            iou=IOU,
            device=DEVICE,
            verbose=False,
        )
    finally:
        predictor.postprocess = original_postprocess

    if not results:
        raise RuntimeError("Ultralytics returned no results")

    boxes = getattr(results[0], "boxes", None)
    if boxes is None:
        raise RuntimeError("Model returned no axis-aligned boxes")

    xywh = boxes.xywh.detach().float().cpu().numpy()
    scores = boxes.conf.detach().float().cpu().numpy()
    classes = boxes.cls.detach().int().cpu().numpy()

    post_nms = []
    for i, (box, score, class_id) in enumerate(zip(xywh, scores, classes)):
        x, y, width, height = map(float, box)
        post_nms.append({
            "index": i,
            "x_center": x,
            "y_center": y,
            "width_px": width,
            "height_px": height,
            "area_px2": width * height,
            "aspect_ratio_symmetric": max(width / height, height / width),
            "score_raw": float(score),
            "class_id": int(class_id),
        })

    report = {
        "experiment": "xview3-vv-pre-nms-audit-20261015",
        "checkpoint": str(WEIGHTS),
        "checkpoint_sha256": sha256_file(WEIGHTS),
        "crop": str(CROP),
        "crop_sha256": sha256_file(CROP),
        "ultralytics_version": ultralytics.__version__,
        "torch_version": torch.__version__,
        "device": DEVICE,
        "imgsz": IMGSZ,
        "conf": CONF,
        "iou": IOU,
        "preprocessing": preprocessing,
        "raw_model_output": capture.get("raw_tensor"),
        "post_nms_count": len(post_nms),
        "post_nms_score_summary": (
            {
                "min": float(scores.min()),
                "median": float(np.median(scores)),
                "max": float(scores.max()),
                "mean": float(scores.mean()),
            } if scores.size else None
        ),
        "post_nms_boxes": post_nms,
        "limitations": [
            "Raw output is the tensor passed to Ultralytics postprocessing, before NMS.",
            "Tensor shape alone does not establish its decoded box layout.",
            "This diagnostic rerun is not an independent performance evaluation.",
            "Detector scores are uncalibrated and the checkpoint is HRSID-trained.",
        ],
    }

    output = OUT_DIR / "pre_nms_audit.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== PRE-NMS AUDIT ===")
    print("Raw model output:")
    print(json.dumps(report["raw_model_output"], indent=2))
    print("\nPost-NMS count:", report["post_nms_count"])
    print("Post-NMS score summary:", report["post_nms_score_summary"])
    print("\nCheckpoint SHA256:", report["checkpoint_sha256"])
    print("Crop SHA256:", report["crop_sha256"])
    print("\nSaved:", output)


if __name__ == "__main__":
    main()
