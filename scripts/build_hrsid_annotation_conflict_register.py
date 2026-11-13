from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANN_DIR = ROOT / "data/raw/hrsid_jpg/HRSID_JPG/annotations"
PROCESSED = ROOT / "data/processed/hrsid_yolo_aabb_seed2026"
OUT_ROOT = ROOT / "artifacts/validation"

PAIRS = [
    ("pair_1", "P0105_0_800_8400_9200.jpg", "P0106_0_800_8400_9200.jpg"),
    ("pair_2", "P0115_4200_5000_9000_9800.jpg", "P0116_4200_5000_9000_9800.jpg"),
]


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


def image_and_annotations(coco: dict, filename: str) -> tuple[dict, list[dict]]:
    matches = [im for im in coco["images"] if im.get("file_name") == filename]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one image entry for {filename}; found {len(matches)}"
        )
    info = matches[0]
    anns = [
        ann for ann in coco["annotations"]
        if ann.get("image_id") == info["id"]
    ]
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


def box_string(ann: dict) -> str:
    return ",".join(f"{float(v):.6f}" for v in ann["bbox"])


def exact_box_key(ann: dict) -> tuple:
    return (
        ann.get("category_id"),
        *(round(float(v), 6) for v in ann["bbox"]),
        ann.get("iscrowd", 0),
    )


def compare_annotations(
    pair_id: str,
    left_name: str,
    right_name: str,
    left_anns: list[dict],
    right_anns: list[dict],
) -> tuple[list[dict], dict]:
    # Exact record matching is separate from geometric candidate matching.
    left_exact = {}
    right_exact = {}
    for i, ann in enumerate(left_anns):
        left_exact.setdefault(exact_box_key(ann), []).append(i)
    for j, ann in enumerate(right_anns):
        right_exact.setdefault(exact_box_key(ann), []).append(j)

    exact_left = set()
    exact_right = set()
    for key in left_exact.keys() & right_exact.keys():
        n = min(len(left_exact[key]), len(right_exact[key]))
        exact_left.update(left_exact[key][:n])
        exact_right.update(right_exact[key][:n])

    # Greedy one-to-one matching by descending IoU; diagnostic only.
    candidates = []
    for i, left in enumerate(left_anns):
        for j, right in enumerate(right_anns):
            if left.get("category_id") != right.get("category_id"):
                continue
            score = iou(left, right)
            if score > 0:
                candidates.append((score, i, j))
    candidates.sort(reverse=True)

    matched_left = {}
    matched_right = {}
    for score, i, j in candidates:
        if score < 0.5:
            break
        if i in matched_left or j in matched_right:
            continue
        matched_left[i] = (j, score)
        matched_right[j] = (i, score)

    rows = []

    def add_row(side, name, index, ann, exact, matched):
        counterpart = None
        score = None
        status = "unmatched_at_iou_0.5_candidate_threshold"
        if exact:
            status = "exact_box_match"
        elif matched is not None:
            other_index, score = matched
            counterpart = other_index + 1
            status = "overlapping_box_disagreement_candidate"

        rows.append({
            "pair_id": pair_id,
            "side": side,
            "filename": name,
            "annotation_number": index + 1,
            "annotation_id": ann.get("id"),
            "category_id": ann.get("category_id"),
            "bbox_xywh": box_string(ann),
            "iscrowd": ann.get("iscrowd", 0),
            "exact_box_match": exact,
            "candidate_counterpart_annotation_number": counterpart,
            "candidate_iou": round(score, 6) if score is not None else "",
            "review_status": status,
            "interpretation_note": (
                "Candidate correspondence only; not an adjudication of correctness."
            ),
        })

    for i, ann in enumerate(left_anns):
        add_row(
            "validation_named", left_name, i, ann,
            i in exact_left, matched_left.get(i)
        )
    for j, ann in enumerate(right_anns):
        add_row(
            "test_named", right_name, j, ann,
            j in exact_right, matched_right.get(j)
        )

    summary = {
        "pair_id": pair_id,
        "validation_filename": left_name,
        "test_filename": right_name,
        "validation_annotation_count": len(left_anns),
        "test_annotation_count": len(right_anns),
        "exact_box_match_count": len(exact_left),
        "candidate_geometric_matches_iou_ge_0_5": len(matched_left),
        "validation_unmatched_at_iou_0_5": len(left_anns) - len(matched_left),
        "test_unmatched_at_iou_0_5": len(right_anns) - len(matched_right),
        "matching_method": "greedy one-to-one IoU matching within category",
        "iou_threshold": 0.5,
        "warning": (
            "Unmatched means no one-to-one same-category candidate reached the "
            "threshold. It does not prove that a target is absent or an annotation "
            "is wrong. Greedy matching is not globally optimal."
        ),
    }
    return rows, summary


def main() -> None:
    combined_path = ANN_DIR / "train_test2017.json"
    train_path = ANN_DIR / "train2017.json"
    test_path = ANN_DIR / "test2017.json"
    manifest_path = PROCESSED / "dataset_manifest.json"

    combined = load_coco(combined_path)
    train = load_coco(train_path)
    test = load_coco(test_path)
    manifest = load_coco(manifest_path)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = OUT_ROOT / f"hrsid_annotation_conflict_register_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    pair_summaries = []
    all_rows = []

    for pair_id, left_name, right_name in PAIRS:
        left_info, left_anns = image_and_annotations(combined, left_name)
        right_info, right_anns = image_and_annotations(combined, right_name)

        left_image = PROCESSED / "images/val" / left_name
        right_image = PROCESSED / "images/test" / right_name
        if not left_image.is_file() or not right_image.is_file():
            raise FileNotFoundError(f"Processed image missing for {pair_id}")

        left_hash = sha256_file(left_image)
        right_hash = sha256_file(right_image)
        if left_hash != right_hash:
            raise ValueError(f"Image hashes differ for {pair_id}; refusing comparison.")

        rows, summary = compare_annotations(
            pair_id, left_name, right_name, left_anns, right_anns
        )
        summary.update({
            "validation_image_sha256": left_hash,
            "test_image_sha256": right_hash,
            "image_bytes_identical": left_hash == right_hash,
            "validation_combined_coco_image_id": left_info["id"],
            "test_combined_coco_image_id": right_info["id"],
        })
        pair_summaries.append(summary)
        all_rows.extend(rows)

    box_csv = out_dir / "box_level_comparison.csv"
    with box_csv.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    report = {
        "audit_type": "read_only_hrsid_duplicate_annotation_conflict_register",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_files": {
            str(p.relative_to(ROOT)): sha256_file(p)
            for p in [combined_path, train_path, test_path, manifest_path]
        },
        "processed_manifest_note": (
            "Manifest was read as an input and was not modified."
        ),
        "pairs": pair_summaries,
        "outputs": {
            "box_level_comparison_csv": str(box_csv.relative_to(ROOT)),
        },
        "limitations": [
            "Exact image-byte equality does not by itself establish source-scene identity.",
            "IoU matches are candidate correspondences, not adjudicated vessel identities.",
            "The COCO annotations do not establish which conflicting box is correct.",
            "No image, label, or manifest was modified.",
            "This report does not authorize training.",
        ],
    }

    report_path = out_dir / "conflict_register.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("HRSID ANNOTATION CONFLICT REGISTER COMPLETE")
    print(f"Output directory: {out_dir}")
    for pair in pair_summaries:
        print(
            f"{pair['pair_id']}: "
            f"annotations={pair['validation_annotation_count']} vs "
            f"{pair['test_annotation_count']}; "
            f"exact boxes={pair['exact_box_match_count']}; "
            f"IoU>=0.5 candidate pairs="
            f"{pair['candidate_geometric_matches_iou_ge_0_5']}"
        )
    print(f"JSON register: {report_path}")
    print(f"Box-level CSV: {box_csv}")
    print("Source images, annotations, and manifest modified: NO")
    print("Training authorized: NO")


if __name__ == "__main__":
    main()
