from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "hrsid_jpg" / "HRSID_JPG" / "annotations"
PROCESSED = ROOT / "data" / "processed" / "hrsid_yolo_aabb_seed2026"
OUT_ROOT = ROOT / "artifacts" / "validation"

PAIRS = [
    (
        "pair_1",
        "P0105_0_800_8400_9200.jpg",
        "P0106_0_800_8400_9200.jpg",
    ),
    (
        "pair_2",
        "P0115_4200_5000_9000_9800.jpg",
        "P0116_4200_5000_9000_9800.jpg",
    ),
]

COCO_FILES = [
    DATA / "train2017.json",
    DATA / "test2017.json",
    DATA / "train_test2017.json",
]


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_coco(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required COCO file missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def annotation_signature(annotation: dict) -> tuple:
    bbox = annotation.get("bbox", [])
    return (
        int(annotation.get("category_id", -1)),
        tuple(round(float(v), 6) for v in bbox),
        int(annotation.get("iscrowd", 0)),
    )


def get_file_annotations(coco: dict, filename: str) -> dict:
    images = [
        image for image in coco.get("images", [])
        if image.get("file_name") == filename
    ]
    if len(images) != 1:
        return {
            "filename": filename,
            "image_matches": len(images),
            "image_metadata": images,
            "annotations": [],
            "error": f"Expected one image entry, found {len(images)}",
        }

    image = images[0]
    image_id = image["id"]
    annotations = [
        annotation for annotation in coco.get("annotations", [])
        if annotation.get("image_id") == image_id
    ]
    annotations.sort(key=annotation_signature)

    return {
        "filename": filename,
        "image_matches": 1,
        "image_metadata": {
            "id": image.get("id"),
            "file_name": image.get("file_name"),
            "width": image.get("width"),
            "height": image.get("height"),
        },
        "annotations": [
            {
                "annotation_id": a.get("id"),
                "category_id": a.get("category_id"),
                "bbox_xywh": a.get("bbox"),
                "area": a.get("area"),
                "iscrowd": a.get("iscrowd", 0),
                "signature": list(annotation_signature(a)),
            }
            for a in annotations
        ],
        "signature_counts": dict(Counter(
            json.dumps(annotation_signature(a), separators=(",", ":"))
            for a in annotations
        )),
    }


def compare_annotation_sets(left: dict, right: dict) -> dict:
    left_counter = Counter(
        tuple(a["signature"]) for a in left.get("annotations", [])
    )
    right_counter = Counter(
        tuple(a["signature"]) for a in right.get("annotations", [])
    )
    common = left_counter & right_counter
    only_left = left_counter - right_counter
    only_right = right_counter - left_counter

    return {
        "left_annotation_count": sum(left_counter.values()),
        "right_annotation_count": sum(right_counter.values()),
        "exact_shared_annotation_count": sum(common.values()),
        "left_only_annotation_count": sum(only_left.values()),
        "right_only_annotation_count": sum(only_right.values()),
        "left_only_signatures": [
            {"category_id": sig[0], "bbox_xywh": list(sig[1]),
             "iscrowd": sig[2], "multiplicity": count}
            for sig, count in sorted(only_left.items())
        ],
        "right_only_signatures": [
            {"category_id": sig[0], "bbox_xywh": list(sig[1]),
             "iscrowd": sig[2], "multiplicity": count}
            for sig, count in sorted(only_right.items())
        ],
    }


def read_yolo_labels(split: str, filename: str) -> dict:
    label_path = (
        PROCESSED / "labels" / split /
        (Path(filename).stem + ".txt")
    )
    if not label_path.is_file():
        return {
            "path": str(label_path),
            "exists": False,
            "sha256": None,
            "lines": [],
            "error": "Label file not found",
        }

    lines = [
        line.strip()
        for line in label_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {
        "path": str(label_path),
        "exists": True,
        "sha256": sha256_file(label_path),
        "lines": lines,
        "line_count": len(lines),
    }


def main() -> None:
    for path in COCO_FILES:
        if not path.is_file():
            raise FileNotFoundError(f"Missing source annotation file: {path}")

    coco_data = {
        path.name: load_coco(path)
        for path in COCO_FILES
    }

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = OUT_ROOT / f"hrsid_annotation_conflict_review_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    report = {
        "review_type": "read_only_duplicate_image_annotation_conflict_review",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "REVIEW_ONLY_NO_LABELS_MODIFIED",
        "source_files": {
            path.name: {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256_file(path),
            }
            for path in COCO_FILES
        },
        "pairs": [],
        "limitations": [
            "Bounding-box comparison uses category_id, bbox xywh and iscrowd.",
            "Annotation IDs are excluded from semantic equality.",
            "Matching boxes do not prove that the annotations are complete or correct.",
            "YOLO label lines are reported separately and are not silently reconciled with COCO.",
            "This report does not authorize training or establish source-scene independence.",
        ],
    }

    rows = []

    for pair_id, left_name, right_name in PAIRS:
        pair_result = {
            "pair_id": pair_id,
            "filenames": [left_name, right_name],
            "source_annotations": {},
            "comparisons": {},
            "processed_yolo_labels": {},
        }

        for source_name, coco in coco_data.items():
            left = get_file_annotations(coco, left_name)
            right = get_file_annotations(coco, right_name)

            pair_result["source_annotations"][source_name] = {
                left_name: left,
                right_name: right,
            }
            pair_result["comparisons"][source_name] = compare_annotation_sets(
                left, right
            )

        for filename, split in ((left_name, "val"), (right_name, "test")):
            pair_result["processed_yolo_labels"][filename] = read_yolo_labels(
                split, filename
            )

        report["pairs"].append(pair_result)

        for source_name, comparison in pair_result["comparisons"].items():
            rows.append({
                "pair_id": pair_id,
                "source_json": source_name,
                "left_filename": left_name,
                "right_filename": right_name,
                "left_annotation_count": comparison["left_annotation_count"],
                "right_annotation_count": comparison["right_annotation_count"],
                "exact_shared_annotation_count": comparison["exact_shared_annotation_count"],
                "left_only_annotation_count": comparison["left_only_annotation_count"],
                "right_only_annotation_count": comparison["right_only_annotation_count"],
            })

    json_path = output_dir / "annotation_conflict_review.json"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    csv_path = output_dir / "annotation_comparison_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("HRSID ANNOTATION CONFLICT REVIEW COMPLETE")
    print(f"Output directory: {output_dir}")
    print(f"JSON report: {json_path}")
    print(f"CSV summary: {csv_path}")
    print("Source files modified: NO")
    print("Processed labels modified: NO")
    print("Training authorized: NO")
    print("\nComparison summary:")
    for row in rows:
        print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
