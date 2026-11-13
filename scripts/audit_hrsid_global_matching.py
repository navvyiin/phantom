from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
ANN_DIR = ROOT / "data/raw/hrsid_jpg/HRSID_JPG/annotations"
PROCESSED = ROOT / "data/processed/hrsid_yolo_aabb_seed2026"
OUT_ROOT = ROOT / "artifacts/validation"

PAIRS = [
    ("pair_1", "P0105_0_800_8400_9200.jpg", "P0106_0_800_8400_9200.jpg"),
    ("pair_2", "P0115_4200_5000_9000_9800.jpg", "P0116_4200_5000_9000_9800.jpg"),
]
THRESHOLDS = (0.3, 0.5, 0.7)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_coco(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def get_annotations(coco: dict, filename: str) -> tuple[dict, list[dict]]:
    images = [im for im in coco["images"] if im.get("file_name") == filename]
    if len(images) != 1:
        raise ValueError(f"Expected one image entry for {filename}; found {len(images)}")
    info = images[0]
    anns = [a for a in coco["annotations"] if a.get("image_id") == info["id"]]
    return info, anns


def box_xyxy(ann: dict) -> tuple[float, float, float, float]:
    x, y, w, h = map(float, ann["bbox"])
    return x, y, x + w, y + h


def iou(a: dict, b: dict) -> float:
    ax1, ay1, ax2, ay2 = box_xyxy(a)
    bx1, by1, bx2, by2 = box_xyxy(b)

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def exact_key(ann: dict) -> tuple:
    return (
        ann.get("category_id"),
        *(round(float(v), 6) for v in ann["bbox"]),
        ann.get("iscrowd", 0),
    )


def bbox_text(ann: dict) -> str:
    return ",".join(f"{float(v):.6f}" for v in ann["bbox"])


def global_assignment(
    left: list[dict],
    right: list[dict],
    threshold: float,
) -> tuple[dict[int, tuple[int, float]], dict[int, tuple[int, float]]]:
    """Maximize total IoU over eligible same-category one-to-one pairs."""
    if not left or not right:
        return {}, {}

    weights = np.zeros((len(left), len(right)), dtype=np.float64)
    ious = np.zeros_like(weights)

    for i, a in enumerate(left):
        for j, b in enumerate(right):
            if a.get("category_id") != b.get("category_id"):
                continue
            score = iou(a, b)
            ious[i, j] = score
            if score >= threshold:
                weights[i, j] = score

    row_ind, col_ind = linear_sum_assignment(weights, maximize=True)

    left_matches = {}
    right_matches = {}
    for i, j in zip(row_ind.tolist(), col_ind.tolist()):
        score = float(ious[i, j])
        if score >= threshold and weights[i, j] > 0:
            left_matches[i] = (j, score)
            right_matches[j] = (i, score)

    return left_matches, right_matches


def exact_matches(
    left: list[dict],
    right: list[dict],
) -> tuple[set[int], set[int]]:
    left_index: dict[tuple, list[int]] = {}
    right_index: dict[tuple, list[int]] = {}

    for i, ann in enumerate(left):
        left_index.setdefault(exact_key(ann), []).append(i)
    for j, ann in enumerate(right):
        right_index.setdefault(exact_key(ann), []).append(j)

    matched_left: set[int] = set()
    matched_right: set[int] = set()

    for key in left_index.keys() & right_index.keys():
        count = min(len(left_index[key]), len(right_index[key]))
        matched_left.update(left_index[key][:count])
        matched_right.update(right_index[key][:count])

    return matched_left, matched_right


def main() -> None:
    combined_path = ANN_DIR / "train_test2017.json"
    train_path = ANN_DIR / "train2017.json"
    test_path = ANN_DIR / "test2017.json"
    manifest_path = PROCESSED / "dataset_manifest.json"

    combined = load_coco(combined_path)
    # Load and hash source split files to preserve their provenance in the report.
    load_coco(train_path)
    load_coco(test_path)
    load_coco(manifest_path)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = OUT_ROOT / f"hrsid_global_matching_audit_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    pair_summaries = []
    all_rows = []

    for pair_id, left_name, right_name in PAIRS:
        left_info, left_anns = get_annotations(combined, left_name)
        right_info, right_anns = get_annotations(combined, right_name)

        left_image = PROCESSED / "images/val" / left_name
        right_image = PROCESSED / "images/test" / right_name
        if not left_image.is_file() or not right_image.is_file():
            raise FileNotFoundError(f"Processed image missing for {pair_id}")

        left_hash = sha256_file(left_image)
        right_hash = sha256_file(right_image)
        if left_hash != right_hash:
            raise ValueError(f"Image hashes differ for {pair_id}; refusing comparison.")

        exact_left, exact_right = exact_matches(left_anns, right_anns)
        pair_threshold_summaries = []

        for threshold in THRESHOLDS:
            left_matches, right_matches = global_assignment(
                left_anns, right_anns, threshold
            )
            match_count = len(left_matches)

            pair_threshold_summaries.append({
                "iou_threshold": threshold,
                "global_match_count": match_count,
                "exact_matches": len(exact_left),
                "non_exact_geometric_matches": sum(
                    1 for i, (j, _) in left_matches.items()
                    if i not in exact_left or j not in exact_right
                ),
                "validation_unassigned": len(left_anns) - match_count,
                "test_unassigned": len(right_anns) - match_count,
                "total_iou_of_assigned_pairs": round(
                    sum(score for _, score in left_matches.values()), 8
                ),
                "assignment_method": "scipy linear_sum_assignment; maximum total IoU",
            })

            for side, filename, annotations, matches, exact_set in [
                ("validation_named", left_name, left_anns, left_matches, exact_left),
                ("test_named", right_name, right_anns, right_matches, exact_right),
            ]:
                for index, ann in enumerate(annotations):
                    matched = matches.get(index)
                    counterpart = ""
                    score_value = ""
                    if matched is not None:
                        other_index, score = matched
                        counterpart = other_index + 1
                        score_value = round(score, 6)

                    if index in exact_set:
                        exact_status = "exact_box_match"
                    else:
                        exact_status = "not_an_exact_box_match"

                    if matched is None:
                        assignment_status = "unassigned_at_this_threshold"
                    elif index in exact_set:
                        assignment_status = "assigned_exact_box"
                    else:
                        assignment_status = "assigned_non_exact_candidate"

                    all_rows.append({
                        "pair_id": pair_id,
                        "iou_threshold": threshold,
                        "side": side,
                        "filename": filename,
                        "annotation_number": index + 1,
                        "annotation_id": ann.get("id"),
                        "category_id": ann.get("category_id"),
                        "bbox_xywh": bbox_text(ann),
                        "exact_match_status": exact_status,
                        "counterpart_annotation_number": counterpart,
                        "assigned_iou": score_value,
                        "assignment_status": assignment_status,
                    })

        pair_summaries.append({
            "pair_id": pair_id,
            "validation_filename": left_name,
            "test_filename": right_name,
            "validation_annotation_count": len(left_anns),
            "test_annotation_count": len(right_anns),
            "image_sha256": left_hash,
            "image_bytes_identical": True,
            "validation_combined_coco_image_id": left_info["id"],
            "test_combined_coco_image_id": right_info["id"],
            "exact_box_match_count": len(exact_left),
            "threshold_results": pair_threshold_summaries,
        })

    csv_path = out_dir / "global_matching_box_level.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    report = {
        "audit_type": "read_only_hrsid_global_annotation_matching_sensitivity",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_file_sha256": {
            str(path.relative_to(ROOT)): sha256_file(path)
            for path in [combined_path, train_path, test_path, manifest_path]
        },
        "thresholds": list(THRESHOLDS),
        "method": {
            "assignment": "Maximum-total-IoU one-to-one assignment using scipy",
            "eligibility": "Same category and IoU at least the current threshold",
            "exact_matching": "Separately counted using category, bbox rounded to 6 decimals, and iscrowd",
            "warning": (
                "Geometric assignment is not annotation adjudication. A match does not "
                "prove identical target identity; an unassigned box does not prove an "
                "omission or incorrect annotation. Results depend on the IoU threshold."
            ),
        },
        "pairs": pair_summaries,
        "output_csv": str(csv_path.relative_to(ROOT)),
        "source_images_annotations_and_manifest_modified": False,
        "training_authorized": False,
    }

    report_path = out_dir / "global_matching_summary.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("HRSID GLOBAL MATCHING SENSITIVITY AUDIT COMPLETE")
    print(f"Output directory: {out_dir}")
    for pair in pair_summaries:
        print(
            f"\n{pair['pair_id']}: exact box matches="
            f"{pair['exact_box_match_count']}"
        )
        for result in pair["threshold_results"]:
            print(
                f"  IoU >= {result['iou_threshold']:.1f}: "
                f"matches={result['global_match_count']}, "
                f"validation unassigned={result['validation_unassigned']}, "
                f"test unassigned={result['test_unassigned']}, "
                f"non-exact matches={result['non_exact_geometric_matches']}"
            )
    print(f"JSON summary: {report_path}")
    print(f"Box-level CSV: {csv_path}")
    print("Source images, annotations, and manifest modified: NO")
    print("Training authorized: NO")


if __name__ == "__main__":
    main()
