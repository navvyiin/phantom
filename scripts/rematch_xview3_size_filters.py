import csv
import json
import math
from pathlib import Path

ROOT = Path(r"D:\phantom_v2")
CROP_DIR = ROOT / "artifacts" / "validation" / "xview3_vv_labelled_crop_20261015"
RUN_DIR = ROOT / "artifacts" / "validation" / "xview3_vv_labelled_crop_inference_20261015"
OUT_DIR = RUN_DIR / "visual_error_analysis"

PREDICTIONS_PATH = RUN_DIR / "predictions.json"
REFERENCES_PATH = CROP_DIR / "reference_annotations.json"

CONDITIONS = [
    {"name": "baseline", "max_area": math.inf, "max_aspect": math.inf},
    {"name": "area_le_5000", "max_area": 5000.0, "max_aspect": math.inf},
    {"name": "area_le_2000", "max_area": 2000.0, "max_aspect": math.inf},
    {"name": "area_le_2000_aspect_3", "max_area": 2000.0, "max_aspect": 3.0},
]
IOU_THRESHOLDS = (0.1, 0.5)


def box_iou(a, b):
    """IoU of two axis-aligned [x1, y1, x2, y2] boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    intersection = iw * ih

    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def load_inputs():
    for path in (PREDICTIONS_PATH, REFERENCES_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required input not found: {path}")

    with PREDICTIONS_PATH.open("r", encoding="utf-8-sig") as f:
        pred_doc = json.load(f)
    with REFERENCES_PATH.open("r", encoding="utf-8-sig") as f:
        ref_doc = json.load(f)

    predictions = []
    for index, item in enumerate(pred_doc["predictions"]):
        cx = float(item["col"])
        cy = float(item["row"])
        width = float(item["width_px"])
        height = float(item["height_px"])
        score = float(item["score_raw"])

        if not all(math.isfinite(v) for v in (cx, cy, width, height, score)):
            raise ValueError(f"Non-finite prediction values at index {index}")
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid prediction dimensions at index {index}")

        box = [
            cx - width / 2,
            cy - height / 2,
            cx + width / 2,
            cy + height / 2,
        ]
        area = width * height
        aspect = max(width / height, height / width)

        predictions.append({
            "prediction_index": index,
            "score_raw": score,
            "box": box,
            "width_px": width,
            "height_px": height,
            "area_px2": area,
            "aspect_ratio_symmetric": aspect,
            "detection_id": item.get("detection_id"),
        })

    references = []
    for index, item in enumerate(ref_doc["annotations_intersecting_crop"]):
        coords = item.get("crop_box_xyxy")
        if not isinstance(coords, list) or len(coords) != 4:
            raise ValueError(f"Reference {index} has no valid crop_box_xyxy")

        box = [float(v) for v in coords]
        if not all(math.isfinite(v) for v in box):
            raise ValueError(f"Non-finite reference coordinates at index {index}")
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f"Invalid reference box at index {index}")

        label = str(item.get("is_vessel", "")).strip().lower()
        if label == "true":
            label = "positive"
        elif label == "false":
            label = "negative"
        else:
            label = "unknown"

        references.append({
            "reference_index": index,
            "box": box,
            "label": label,
            "source": item.get("source"),
            "confidence": item.get("confidence"),
            "detect_id": item.get("detect_id"),
        })

    return predictions, references, pred_doc, ref_doc


def greedy_match(predictions, references, threshold):
    """
    Greedy one-to-one matching: sort all prediction/reference pairs by IoU,
    then accept the highest-IoU available pair if it meets the threshold.
    """
    pairs = []
    for pi, pred in enumerate(predictions):
        for ri, ref in enumerate(references):
            iou = box_iou(pred["box"], ref["box"])
            if iou >= threshold:
                pairs.append((iou, pi, ri))

    pairs.sort(key=lambda p: (-p[0], p[1], p[2]))

    used_predictions = set()
    used_references = set()
    matches = []

    for iou, pi, ri in pairs:
        if pi in used_predictions or ri in used_references:
            continue
        used_predictions.add(pi)
        used_references.add(ri)
        matches.append((pi, ri, iou))

    return matches, used_predictions, used_references


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions, references, pred_doc, ref_doc = load_inputs()

    rows = []
    match_details = []

    for condition in CONDITIONS:
        kept = [
            p for p in predictions
            if p["area_px2"] <= condition["max_area"]
            and p["aspect_ratio_symmetric"] <= condition["max_aspect"]
        ]

        for threshold in IOU_THRESHOLDS:
            matches, used_p, used_r = greedy_match(kept, references, threshold)

            label_counts = {
                label: sum(1 for _, ri, _ in matches
                           if references[ri]["label"] == label)
                for label in ("positive", "negative", "unknown")
            }

            unmatched_refs = [
                ref for ri, ref in enumerate(references) if ri not in used_r
            ]

            unmatched_label_counts = {
                label: sum(1 for ref in unmatched_refs if ref["label"] == label)
                for label in ("positive", "negative", "unknown")
            }

            rows.append({
                "condition": condition["name"],
                "iou_threshold": threshold,
                "predictions_kept": len(kept),
                "predictions_removed": len(predictions) - len(kept),
                "matched_references_total": len(matches),
                "matched_positive_references": label_counts["positive"],
                "matched_negative_references": label_counts["negative"],
                "matched_unknown_references": label_counts["unknown"],
                "unmatched_predictions": len(kept) - len(used_p),
                "unmatched_positive_references": unmatched_label_counts["positive"],
                "unmatched_negative_references": unmatched_label_counts["negative"],
                "unmatched_unknown_references": unmatched_label_counts["unknown"],
                "positive_reference_count": sum(
                    1 for r in references if r["label"] == "positive"
                ),
                "negative_reference_count": sum(
                    1 for r in references if r["label"] == "negative"
                ),
                "unknown_reference_count": sum(
                    1 for r in references if r["label"] == "unknown"
                ),
            })

            for pi, ri, iou in matches:
                pred = kept[pi]
                ref = references[ri]
                match_details.append({
                    "condition": condition["name"],
                    "iou_threshold": threshold,
                    "prediction_index": pred["prediction_index"],
                    "score_raw": pred["score_raw"],
                    "prediction_area_px2": pred["area_px2"],
                    "prediction_width_px": pred["width_px"],
                    "prediction_height_px": pred["height_px"],
                    "reference_index": ref["reference_index"],
                    "reference_label": ref["label"],
                    "reference_source": ref["source"],
                    "reference_confidence": ref["confidence"],
                    "reference_detect_id": ref["detect_id"],
                    "iou": iou,
                })

    summary_path = OUT_DIR / "size_filter_rematched_summary.csv"
    details_path = OUT_DIR / "size_filter_rematched_pairs.csv"
    report_path = OUT_DIR / "size_filter_rematched_report.json"

    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    detail_fields = list(match_details[0].keys()) if match_details else [
        "condition", "iou_threshold", "prediction_index", "score_raw",
        "prediction_area_px2", "prediction_width_px", "prediction_height_px",
        "reference_index", "reference_label", "reference_source",
        "reference_confidence", "reference_detect_id", "iou"
    ]
    with details_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=detail_fields)
        writer.writeheader()
        writer.writerows(match_details)

    report = {
        "experiment": "xview3-vv-labelled-crop-diagnostic-20261015",
        "prediction_count_before_filtering": len(predictions),
        "reference_count": len(references),
        "reference_label_counts": {
            label: sum(1 for r in references if r["label"] == label)
            for label in ("positive", "negative", "unknown")
        },
        "matching_method": (
            "Greedy one-to-one axis-aligned IoU assignment, recomputed "
            "independently for every condition and IoU threshold"
        ),
        "conditions": CONDITIONS,
        "results": rows,
        "limitations": [
            "The crop was selected using annotations; this is not an independent evaluation.",
            "The detector was trained on HRSID, not Sentinel-1.",
            "Detector scores are uncalibrated.",
            "Unmatched predictions are not automatically false positives.",
            "The greedy assignment is not globally optimal.",
            "Size and aspect thresholds are exploratory, not production settings.",
        ],
        "input_prediction_manifest": pred_doc.get("manifest"),
        "reference_scene_id": ref_doc.get("scene_id"),
    }

    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    print("\n=== REMATCHED RESULTS ===")
    columns = [
        "condition", "iou_threshold", "predictions_kept",
        "matched_positive_references", "matched_negative_references",
        "unmatched_predictions", "unmatched_positive_references",
        "unmatched_negative_references",
    ]
    widths = {col: max(len(col), *(len(str(row[col])) for row in rows))
              for col in columns}
    print(" | ".join(col.ljust(widths[col]) for col in columns))
    print("-+-".join("-" * widths[col] for col in columns))
    for row in rows:
        print(" | ".join(str(row[col]).ljust(widths[col]) for col in columns))

    print("\nReference labels:", report["reference_label_counts"])
    print("\n=== OUTPUT FILES ===")
    print(summary_path)
    print(details_path)
    print(report_path)


if __name__ == "__main__":
    main()
