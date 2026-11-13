import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.detect import predict as detect_predict

ROOT = Path(r"D:\phantom_v2")
WEIGHTS = ROOT / "runs" / "phantom-detection" / "hrsid-smoke-1epoch" / "weights" / "best.pt"
RUN_DIR = ROOT / "artifacts" / "validation" / "xview3_vv_labelled_crop_inference_20261015"
AUDIT_DIR = RUN_DIR / "pre_nms_audit"
PREDICTIONS_PATH = RUN_DIR / "predictions.json"
PREVIOUS_AUDIT_PATH = AUDIT_DIR / "pre_nms_audit.json"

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


def quantiles(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"count": 0}
    return {
        "count": int(arr.size),
        "min": float(arr.min()),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
    }


def decode_raw_tensor(prediction, threshold):
    """
    Decode the verified single-class YOLO output layout:
    [batch, 4 + classes, candidates], where box channels are xywh
    and channel 4 is the class confidence for this single-class model.
    """
    if isinstance(prediction, (tuple, list)):
        if not prediction or not torch.is_tensor(prediction[0]):
            raise ValueError("Unexpected raw model output container")
        tensor = prediction[0]
    else:
        tensor = prediction

    if not torch.is_tensor(tensor) or tensor.ndim != 3:
        raise ValueError(f"Expected 3D raw tensor, got {type(tensor)}")

    # Expected single-class output, with 4 box channels + 1 class score.
    if tensor.shape[1] != 5:
        raise ValueError(
            f"Expected [batch, 5, candidates] for single-class detection, "
            f"got {tuple(tensor.shape)}"
        )

    batch = tensor.detach().float().cpu()
    if batch.shape[0] != 1:
        raise ValueError(f"Expected batch size 1, got {batch.shape[0]}")

    arr = batch[0].numpy().T  # [candidate, 5]
    if not np.isfinite(arr).all():
        raise ValueError("Raw tensor contains non-finite values")

    # Scores below threshold are not passed into NMS as eligible detections.
    eligible = arr[:, 4] >= threshold
    rows = []

    for index in np.flatnonzero(eligible):
        x, y, width, height, score = map(float, arr[index, :5])
        if width <= 0 or height <= 0:
            continue

        rows.append({
            "candidate_index": int(index),
            "x_center_model_px": x,
            "y_center_model_px": y,
            "width_model_px": width,
            "height_model_px": height,
            "area_model_px2": width * height,
            "aspect_ratio_symmetric": max(width / height, height / width),
            "score_raw": score,
        })

    return tensor, arr, rows


def summarize_geometry(rows):
    if not rows:
        return {"count": 0}

    widths = [r["width_model_px"] for r in rows]
    heights = [r["height_model_px"] for r in rows]
    areas = [r["area_model_px2"] for r in rows]
    aspects = [r["aspect_ratio_symmetric"] for r in rows]
    scores = [r["score_raw"] for r in rows]

    return {
        "count": len(rows),
        "scores": quantiles(scores),
        "width_model_px": quantiles(widths),
        "height_model_px": quantiles(heights),
        "area_model_px2": quantiles(areas),
        "aspect_ratio_symmetric": quantiles(aspects),
        "area_over_2000_model_px2": sum(a > 2000 for a in areas),
        "area_over_5000_model_px2": sum(a > 5000 for a in areas),
        "width_over_80_model_px": sum(w > 80 for w in widths),
        "height_over_60_model_px": sum(h > 60 for h in heights),
    }


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    for path in (WEIGHTS, PREDICTIONS_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    saved = json.loads(PREDICTIONS_PATH.read_text(encoding="utf-8-sig"))
    original_predictions = saved.get("predictions", [])

    model = YOLO(str(WEIGHTS), task="detect")
    model.to(DEVICE)

    # Load the same crop using the same preprocessing logic as the corrected audit.
    # This reuses the RGB image created by reading the original crop and applying
    # dB -> linear power -> percentile scaling.
    from pathlib import Path as _Path
    import rasterio

    crop_path = ROOT / "artifacts" / "validation" / "xview3_vv_labelled_crop_20261015" / "vv_labelled_crop_1024.tif"
    with rasterio.open(crop_path) as src:
        raw = src.read(1, masked=True).astype(np.float32)
        nodata = src.nodata

    db = np.asarray(raw.filled(np.nan), dtype=np.float32)
    valid = (~np.ma.getmaskarray(raw)) & np.isfinite(db)
    if nodata is not None:
        valid &= db != float(nodata)
    if not valid.any():
        raise ValueError("No valid pixels in crop")

    linear = np.full(db.shape, np.nan, dtype=np.float32)
    linear[valid] = np.power(10.0, db[valid] / 10.0)
    valid &= np.isfinite(linear) & (linear > 0)
    if not valid.any():
        raise ValueError("No positive linear-power pixels remain")

    low, high = np.percentile(linear[valid], [1.0, 99.0])
    scaled = np.zeros(linear.shape, dtype=np.uint8)
    if high > low:
        scaled[valid] = np.rint(
            np.clip((linear[valid] - low) / (high - low), 0, 1) * 255
        ).astype(np.uint8)
    fill_value = int(np.median(scaled[valid]))
    scaled[~valid] = fill_value
    rgb = np.repeat(scaled[:, :, None], 3, axis=2)

    # Initialize Ultralytics predictor, then capture its pre-NMS input on the
    # next call. Only the diagnostic run is affected.
    model.predict(
        source=rgb, imgsz=IMGSZ, conf=CONF, iou=IOU,
        device=DEVICE, verbose=False
    )
    predictor = model.predictor
    if predictor is None:
        raise RuntimeError("Ultralytics predictor was not initialized")

    original_postprocess = predictor.postprocess
    captured = {}

    def capture_postprocess(preds, img, orig_imgs, **kwargs):
        if isinstance(preds, (tuple, list)):
            captured["raw_output"] = [
                item.detach().clone() if torch.is_tensor(item) else item
                for item in preds
            ]
        else:
            captured["raw_output"] = preds.detach().clone()
        return original_postprocess(preds, img, orig_imgs, **kwargs)

    predictor.postprocess = capture_postprocess
    try:
        normal_results = model.predict(
            source=rgb, imgsz=IMGSZ, conf=CONF, iou=IOU,
            device=DEVICE, verbose=False
        )
    finally:
        predictor.postprocess = original_postprocess

    if not normal_results:
        raise RuntimeError("Ultralytics returned no normal results")
    if "raw_output" not in captured:
        raise RuntimeError("Failed to capture pre-NMS tensor")

    raw_tensor, raw_array, raw_rows = decode_raw_tensor(
        captured["raw_output"], CONF
    )

    # Apply the exact installed NMS function to a fresh copy of the raw tensor.
    # This is an independent reproduction of model-level NMS.
    nms_fn = detect_predict.nms.non_max_suppression
    nms_input = raw_tensor.clone()
    nms_results = nms_fn(
        nms_input,
        conf_thres=CONF,
        iou_thres=IOU,
        classes=None,
        agnostic=False,
        max_det=300,
        nc=0,
        end2end=getattr(model.model, "end2end", False),
        rotated=False,
    )
    if not nms_results or not torch.is_tensor(nms_results[0]):
        raise RuntimeError("NMS did not return the expected tensor list")

    direct_nms = nms_results[0].detach().float().cpu().numpy()

    normal_boxes = normal_results[0].boxes
    normal_xywh = normal_boxes.xywh.detach().float().cpu().numpy()
    normal_scores = normal_boxes.conf.detach().float().cpu().numpy()

    direct_nms_rows = []
    for i, row in enumerate(direct_nms):
        x1, y1, x2, y2, score, class_id = map(float, row[:6])
        direct_nms_rows.append({
            "index": i,
            "x1_model_px": x1,
            "y1_model_px": y1,
            "x2_model_px": x2,
            "y2_model_px": y2,
            "width_model_px": x2 - x1,
            "height_model_px": y2 - y1,
            "area_model_px2": max(0, x2 - x1) * max(0, y2 - y1),
            "score_raw": score,
            "class_id": int(class_id),
        })

    normal_rows = []
    for i, (row, score) in enumerate(zip(normal_xywh, normal_scores)):
        x, y, width, height = map(float, row)
        normal_rows.append({
            "index": i,
            "x_center_crop_px": x,
            "y_center_crop_px": y,
            "width_crop_px": width,
            "height_crop_px": height,
            "area_crop_px2": width * height,
            "score_raw": float(score),
        })

    # Compare normal post-NMS outputs with the direct NMS output after scaling
    # model-input coordinates (800x800) to the 1024x1024 original crop.
    # This crop is square, so the scale is uniform.
    scale = 1024.0 / IMGSZ
    normal_scaled = np.array([
        [
            row[0] / scale, row[1] / scale,
            row[2] / scale, row[3] / scale, score
        ]
        for row, score in zip(
            np.array([[r["x_center_crop_px"], r["y_center_crop_px"],
                       r["width_crop_px"], r["height_crop_px"]]
                      for r in normal_rows], dtype=float),
            normal_scores,
        )
    ]) if normal_rows else np.empty((0, 5))

    report = {
        "experiment": "xview3-vv-nms-stage-comparison-20261015",
        "checkpoint_sha256": sha256_file(WEIGHTS),
        "crop_sha256": sha256_file(crop_path),
        "ultralytics_version": ultralytics.__version__,
        "torch_version": torch.__version__,
        "device": DEVICE,
        "imgsz": IMGSZ,
        "conf": CONF,
        "iou": IOU,
        "preprocessing": {
            "source_raster": "dB",
            "conversion": "linear_power = 10 ** (dB / 10)",
            "low_linear_power_p1": float(low),
            "high_linear_power_p99": float(high),
            "masked_fill_uint8": fill_value,
        },
        "raw_tensor_shape": list(raw_tensor.shape),
        "raw_tensor_layout_assumption": "[batch, 4 + class_count, candidate_count], xywh plus one class score",
        "raw_candidates_total": int(raw_array.shape[0]),
        "raw_candidates_score_ge_conf": len(raw_rows),
        "raw_candidate_geometry": summarize_geometry(raw_rows),
        "direct_nms_count": len(direct_nms_rows),
        "direct_nms_geometry": summarize_geometry([
            {
                "width_model_px": r["width_model_px"],
                "height_model_px": r["height_model_px"],
                "area_model_px2": r["area_model_px2"],
                "aspect_ratio_symmetric": max(
                    r["width_model_px"] / r["height_model_px"],
                    r["height_model_px"] / r["width_model_px"]
                ) if r["width_model_px"] > 0 and r["height_model_px"] > 0 else math.inf,
                "score_raw": r["score_raw"],
            }
            for r in direct_nms_rows
        ]),
        "normal_predict_nms_count": len(normal_rows),
        "normal_predict_geometry_crop_pixels": summarize_geometry([
            {
                "width_model_px": r["width_crop_px"],
                "height_model_px": r["height_crop_px"],
                "area_model_px2": r["area_crop_px2"],
                "aspect_ratio_symmetric": max(
                    r["width_crop_px"] / r["height_crop_px"],
                    r["height_crop_px"] / r["width_crop_px"]
                ) if r["width_crop_px"] > 0 and r["height_crop_px"] > 0 else math.inf,
                "score_raw": r["score_raw"],
            }
            for r in normal_rows
        ]),
        "saved_phantom_prediction_count": len(original_predictions),
        "saved_phantom_score_summary": quantiles([
            float(p["score_raw"]) for p in original_predictions
        ]),
        "notes": [
            "Raw tensor decoding assumes the single-class YOLO layout confirmed by shape; verify against checkpoint class metadata.",
            "Raw box geometry is in model-input coordinates, before original-image rescaling.",
            "Normal predictor results are mapped to original crop coordinates.",
            "Direct NMS count should be compared with normal predictor output; any discrepancy requires inspecting predictor settings and scaling.",
            "PHANTOM's saved 117 predictions are after its own deduplication stage.",
            "Unmatched predictions are not automatically false positives.",
        ],
    }

    (AUDIT_DIR / "nms_stage_comparison.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    write_csv(AUDIT_DIR / "raw_candidates_above_conf.csv", raw_rows)
    write_csv(AUDIT_DIR / "direct_nms_boxes.csv", direct_nms_rows)
    write_csv(AUDIT_DIR / "normal_predict_boxes.csv", normal_rows)

    print("\n=== NMS STAGE COMPARISON ===")
    for key in (
        "raw_tensor_shape",
        "raw_candidates_total",
        "raw_candidates_score_ge_conf",
        "direct_nms_count",
        "normal_predict_nms_count",
        "saved_phantom_prediction_count",
    ):
        print(f"{key}: {report[key]}")
    print("\nRaw candidate geometry:")
    print(json.dumps(report["raw_candidate_geometry"], indent=2))
    print("\nDirect NMS geometry:")
    print(json.dumps(report["direct_nms_geometry"], indent=2))
    print("\nNormal predictor geometry:")
    print(json.dumps(report["normal_predict_geometry_crop_pixels"], indent=2))
    print("\nSaved:", AUDIT_DIR / "nms_stage_comparison.json")


if __name__ == "__main__":
    main()
