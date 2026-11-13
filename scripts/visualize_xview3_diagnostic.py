from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"D:\phantom_v2")
CROP_DIR = ROOT / "artifacts/validation/xview3_vv_labelled_crop_20261015"
INFER_DIR = ROOT / "artifacts/validation/xview3_vv_labelled_crop_inference_20261015"
RASTER = CROP_DIR / "vv_labelled_crop_1024.tif"
REFERENCES = CROP_DIR / "reference_annotations.json"
PREDICTIONS = INFER_DIR / "predictions.json"
OUT_DIR = INFER_DIR / "visual_error_analysis"
UPSCALE = 2

GREEN = (40, 230, 100)
ORANGE = (255, 165, 40)
YELLOW = (255, 230, 60)
RED = (255, 65, 65)
WHITE = (255, 255, 255)
BLACK = (15, 15, 15)


def load_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def number(value, field):
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric value for {field}: {value!r}") from exc
    if not np.isfinite(result):
        raise ValueError(f"Non-finite numeric value for {field}: {value!r}")
    return result


def first_value(item, names, default=None):
    for name in names:
        if item.get(name) is not None:
            return item[name]
    return default


def get_reference_box(item):
    box = item.get("crop_box_xyxy")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError(
            "Expected crop_box_xyxy with four coordinates; annotation "
            f"{item.get('detect_id', item.get('csv_line', '?'))}"
        )
    x1, y1, x2, y2 = [number(v, "crop_box_xyxy") for v in box]
    return x1, y1, x2, y2


def get_prediction_box(item):
    direct = first_value(item, ("bbox_xyxy", "box_xyxy", "xyxy"))
    if isinstance(direct, (list, tuple)) and len(direct) == 4:
        return tuple(number(v, "bbox_xyxy") for v in direct)

    # In PHANTOM ScenePrediction output, row/col are the pixel centre.
    cx = first_value(item, ("col", "center_col", "centre_col", "x_center", "center_x"))
    cy = first_value(item, ("row", "center_row", "centre_row", "y_center", "center_y"))
    w = first_value(item, ("width_px", "width", "w"))
    h = first_value(item, ("height_px", "height", "h"))

    if None in (cx, cy, w, h):
        raise ValueError(
            "Unrecognised prediction box schema. Keys: " + ", ".join(item.keys())
        )

    cx, cy = number(cx, "centre column"), number(cy, "centre row")
    w, h = number(w, "width_px"), number(h, "height_px")
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def greedy_match(pred_boxes, ref_boxes, threshold):
    candidates = []
    for pi, pbox in enumerate(pred_boxes):
        for ri, rbox in enumerate(ref_boxes):
            overlap = box_iou(pbox, rbox)
            if overlap >= threshold:
                candidates.append((overlap, pi, ri))
    candidates.sort(reverse=True)

    used_predictions = set()
    used_references = set()
    matches = {}

    for overlap, pi, ri in candidates:
        if pi in used_predictions or ri in used_references:
            continue
        used_predictions.add(pi)
        used_references.add(ri)
        matches[pi] = (ri, overlap)

    return matches, used_references


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    reference_doc = load_json(REFERENCES)
    reference_items = reference_doc.get("annotations_intersecting_crop")
    if not isinstance(reference_items, list):
        raise ValueError(
            f"Expected annotations_intersecting_crop in {REFERENCES}; "
            f"keys={list(reference_doc)}"
        )

    prediction_doc = load_json(PREDICTIONS)
    prediction_items = prediction_doc.get("predictions")
    if not isinstance(prediction_items, list):
        raise ValueError(
            f"Expected predictions list in {PREDICTIONS}; keys={list(prediction_doc)}"
        )

    # Display-only stretch. Never use this rendering as analysis input.
    with rasterio.open(RASTER) as src:
        raster = src.read(1, masked=True).astype(np.float32)
        mask = np.ma.getmaskarray(raster)
        valid = raster.data[~mask]
        valid = valid[np.isfinite(valid)]
        if valid.size == 0:
            raise ValueError("Crop raster contains no finite unmasked pixels")

        low, high = np.percentile(valid, [1, 99])
        if high <= low:
            raise ValueError(f"Invalid raster display range: {low}, {high}")

        scaled = np.clip((raster.data - low) / (high - low), 0, 1)
        gray = (scaled * 255).astype(np.uint8)
        gray[mask] = 0
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
        image = Image.fromarray(rgb)

    width, height = image.size
    ref_boxes = [get_reference_box(item) for item in reference_items]
    pred_boxes = [get_prediction_box(item) for item in prediction_items]

    for i, box in enumerate(ref_boxes + pred_boxes):
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f"Invalid box at combined index {i}: {box}")

    matches_01, used_refs_01 = greedy_match(pred_boxes, ref_boxes, 0.1)
    matches_05, used_refs_05 = greedy_match(pred_boxes, ref_boxes, 0.5)

    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    # Reference labels.
    for i, (item, box) in enumerate(zip(reference_items, ref_boxes)):
        vessel = str(item.get("is_vessel", "unknown")).strip().lower()
        if vessel == "true":
            colour, prefix = GREEN, "GT+"
        elif vessel == "false":
            colour, prefix = ORANGE, "GT-"
        else:
            colour, prefix = YELLOW, "GT?"

        x1, y1, x2, y2 = box
        draw.rectangle((x1, y1, x2, y2), outline=colour, width=1)
        draw.text((max(0, x1), max(0, y1 - 10)), f"{prefix}{i}", fill=colour, font=font)

    # Predictions and raw scores.
    for i, (item, box) in enumerate(zip(prediction_items, pred_boxes)):
        score = first_value(item, ("score_raw", "confidence", "score"), "?")
        try:
            score = f"{float(score):.3f}"
        except (TypeError, ValueError):
            score = str(score)

        x1, y1, x2, y2 = box
        draw.rectangle((x1, y1, x2, y2), outline=RED, width=1)
        draw.text(
            (max(0, x1), min(height - 10, max(0, y2))),
            f"P{i} {score}",
            fill=RED,
            font=font,
        )

    image = image.resize(
        (width * UPSCALE, height * UPSCALE),
        Image.Resampling.NEAREST,
    )
    panel_height = 86
    canvas = Image.new("RGB", (image.width, image.height + panel_height), BLACK)
    canvas.paste(image, (0, 0))
    legend = ImageDraw.Draw(canvas)
    y = image.height + 6
    legend.text((10, y), "Green: is_vessel=True reference", fill=GREEN, font=font)
    legend.text((10, y + 15), "Orange: is_vessel=False reference", fill=ORANGE, font=font)
    legend.text((10, y + 30), "Yellow: unknown reference | Red: prediction + raw score", fill=WHITE, font=font)
    legend.text(
        (10, y + 45),
        f"{len(ref_boxes)} references | {len(pred_boxes)} predictions | "
        f"IoU >= 0.1 matches: {len(matches_01)} | IoU >= 0.5 matches: {len(matches_05)}",
        fill=WHITE,
        font=font,
    )

    overlay_path = OUT_DIR / "xview3_vv_labelled_crop_overlay.png"
    canvas.save(overlay_path)

    # CSV audit, including best-overlap reference regardless of threshold.
    csv_path = OUT_DIR / "prediction_match_audit.csv"
    fields = [
        "prediction_index", "score_raw", "class_name",
        "x1", "y1", "x2", "y2",
        "best_reference_index", "best_reference_iou",
        "greedy_match_iou_ge_0_1", "greedy_match_iou_ge_0_5",
        "matched_reference_is_vessel", "matched_reference_source",
        "matched_reference_confidence", "matched_reference_detect_id",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for pi, (pred, pbox) in enumerate(zip(prediction_items, pred_boxes)):
            overlaps = [box_iou(pbox, box) for box in ref_boxes]
            best_ri = int(np.argmax(overlaps)) if overlaps else None
            best_iou = overlaps[best_ri] if best_ri is not None else 0.0
            match01 = matches_01.get(pi)
            match05 = matches_05.get(pi)

            # Prefer the stricter match when both are available.
            selected = match05 if match05 else match01
            ref = reference_items[selected[0]] if selected else {}

            writer.writerow({
                "prediction_index": pi,
                "score_raw": first_value(pred, ("score_raw", "confidence", "score"), ""),
                "class_name": first_value(pred, ("class_name", "class", "name"), ""),
                "x1": pbox[0], "y1": pbox[1], "x2": pbox[2], "y2": pbox[3],
                "best_reference_index": best_ri if best_ri is not None else "",
                "best_reference_iou": round(float(best_iou), 6),
                "greedy_match_iou_ge_0_1": round(match01[1], 6) if match01 else "",
                "greedy_match_iou_ge_0_5": round(match05[1], 6) if match05 else "",
                "matched_reference_is_vessel": ref.get("is_vessel", "") if selected else "",
                "matched_reference_source": ref.get("source", "") if selected else "",
                "matched_reference_confidence": ref.get("confidence", "") if selected else "",
                "matched_reference_detect_id": ref.get("detect_id", "") if selected else "",
            })

    summary = {
        "scene_id": reference_doc.get("scene_id"),
        "raster": str(RASTER),
        "display_stretch_percentiles": {"p1": float(low), "p99": float(high)},
        "reference_count": len(ref_boxes),
        "prediction_count": len(pred_boxes),
        "matching_method": "greedy one-to-one axis-aligned IoU",
        "iou_0_1": {
            "matches": len(matches_01),
            "unmatched_predictions": len(pred_boxes) - len(matches_01),
            "unmatched_references": len(ref_boxes) - len(used_refs_01),
        },
        "iou_0_5": {
            "matches": len(matches_05),
            "unmatched_predictions": len(pred_boxes) - len(matches_05),
            "unmatched_references": len(ref_boxes) - len(used_refs_05),
        },
        "limitations": [
            "Crop was selected using reference annotations.",
            "Detector was trained on HRSID, not this Sentinel-1 scene.",
            "Percentile stretch is for visual inspection only.",
            "Raw detector scores are not calibrated probabilities.",
            "Greedy matching is not a globally optimal assignment.",
            "Unmatched predictions are not automatically false positives.",
        ],
    }

    summary_path = OUT_DIR / "visual_error_analysis_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Visual error analysis complete.")
    print(f"Overlay: {overlay_path}")
    print(f"CSV:     {csv_path}")
    print(f"Summary: {summary_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
