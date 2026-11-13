from __future__ import annotations

import csv
import hashlib
import json
import platform
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

ROOT = Path.cwd()
MANIFEST = ROOT / "data/processed/hrsid_yolo_aabb_seed2026/dataset_manifest.json"
ANNOTATIONS = ROOT / "data/raw/hrsid_jpg/HRSID_JPG/annotations"
PROCESSED_IMAGES = ROOT / "data/processed/hrsid_yolo_aabb_seed2026/images"
OUTPUT_ROOT = ROOT / "artifacts/validation"
PREFIX_RE = re.compile(r"^(P\d+)_", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def annotation_index(path: Path) -> dict[str, dict]:
    if not path.exists():
        raise FileNotFoundError(f"Required annotation source is missing: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    images = {item["id"]: item["file_name"] for item in data.get("images", [])}
    grouped = defaultdict(list)

    for ann in data.get("annotations", []):
        filename = images.get(ann.get("image_id"))
        if filename is None:
            continue
        bbox = ann.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            bbox = None
        grouped[filename].append({
            "category_id": ann.get("category_id"),
            "bbox_xywh": bbox,
            "iscrowd": ann.get("iscrowd", 0),
        })

    result = {}
    for filename in images.values():
        records = grouped.get(filename, [])
        canonical = sorted(
            records,
            key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")),
        )
        result[filename] = {
            "image_id": next(
                image_id for image_id, name in images.items() if name == filename
            ),
            "annotation_count": len(records),
            "annotations": canonical,
            "signature": hashlib.sha256(
                json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        }
    return result


def main() -> int:
    if not MANIFEST.exists():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST}")

    source_paths = {
        "processed_manifest": MANIFEST,
        "train2017": ANNOTATIONS / "train2017.json",
        "test2017": ANNOTATIONS / "test2017.json",
        "train_test2017": ANNOTATIONS / "train_test2017.json",
    }
    for path in source_paths.values():
        if not path.exists():
            raise FileNotFoundError(f"Required input is missing: {path}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = OUTPUT_ROOT / f"hrsid_duplicate_split_audit_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    records = manifest.get("images", [])
    if not records:
        raise ValueError("Manifest has no image records")

    train_annotations = annotation_index(source_paths["train2017"])
    test_annotations = annotation_index(source_paths["test2017"])
    combined_annotations = annotation_index(source_paths["train_test2017"])

    # Compare annotation signatures across the original COCO sources.
    source_comparison = []
    for filename in sorted(set(train_annotations) | set(test_annotations)):
        left = train_annotations.get(filename)
        right = test_annotations.get(filename)
        if left and right:
            source_comparison.append({
                "file_name": filename,
                "train_annotation_count": left["annotation_count"],
                "test_annotation_count": right["annotation_count"],
                "train_signature": left["signature"],
                "test_signature": right["signature"],
                "annotations_identical": left["signature"] == right["signature"],
            })

    # Recompute each processed image hash and compare it with the manifest.
    hash_groups = defaultdict(list)
    prefix_groups = defaultdict(list)
    image_checks = []
    missing_images = []
    hash_mismatches = []

    for record in records:
        split = record.get("split")
        filename = record.get("file_name")
        if not split or not filename:
            raise ValueError(f"Manifest record missing split/file_name: {record}")

        image_path = PROCESSED_IMAGES / split / filename
        if not image_path.is_file():
            missing_images.append({
                "split": split,
                "file_name": filename,
                "expected_path": str(image_path),
            })
            continue

        actual_hash = sha256_file(image_path)
        expected_hash = record.get("image_sha256")
        hash_matches_manifest = actual_hash == expected_hash
        if not hash_matches_manifest:
            hash_mismatches.append({
                "split": split,
                "file_name": filename,
                "manifest_sha256": expected_hash,
                "actual_sha256": actual_hash,
            })

        source_annotation = combined_annotations.get(filename)
        label_signature = source_annotation["signature"] if source_annotation else None
        prefix_match = PREFIX_RE.match(filename)
        prefix = prefix_match.group(1).upper() if prefix_match else None

        item = {
            "split": split,
            "image_id": record.get("image_id"),
            "file_name": filename,
            "image_path": str(image_path),
            "image_sha256": actual_hash,
            "manifest_image_sha256": expected_hash,
            "image_hash_matches_manifest": hash_matches_manifest,
            "manifest_label_sha256": record.get("label_sha256"),
            "annotation_count_manifest": record.get("annotation_count"),
            "annotation_count_combined_coco": (
                source_annotation["annotation_count"] if source_annotation else None
            ),
            "combined_coco_annotation_signature": label_signature,
            "prefix_candidate": prefix,
        }
        image_checks.append(item)
        hash_groups[actual_hash].append(item)
        if prefix:
            prefix_groups[prefix].append(item)

    # Exact image content occurring in more than one split.
    duplicate_groups = []
    duplicate_records = []
    for digest, group in sorted(hash_groups.items()):
        splits = sorted({item["split"] for item in group})
        if len(group) < 2 or len(splits) < 2:
            continue

        signatures = {
            item["combined_coco_annotation_signature"]
            for item in group
            if item["combined_coco_annotation_signature"] is not None
        }
        counts = {
            item["annotation_count_combined_coco"]
            for item in group
            if item["annotation_count_combined_coco"] is not None
        }
        status = (
            "identical"
            if len(signatures) == 1 and len(signatures) > 0 and len(counts) == 1
            else "different"
            if len(signatures) > 1 or len(counts) > 1
            else "unavailable"
        )
        group_id = f"sha256:{digest}"
        duplicate_groups.append({
            "duplicate_group_id": group_id,
            "image_sha256": digest,
            "record_count": len(group),
            "split_count": len(splits),
            "splits": ";".join(splits),
            "filenames": ";".join(sorted({item["file_name"] for item in group})),
            "annotation_consistency_combined_coco": status,
            "annotation_counts_combined_coco": ";".join(
                str(value) for value in sorted(counts, key=lambda x: str(x))
            ),
        })
        for item in group:
            duplicate_records.append({
                "duplicate_group_id": group_id,
                **item,
                "annotation_consistency_combined_coco": status,
            })

    # Candidate filename-prefix overlap. This does NOT establish source-scene identity.
    prefix_rows = []
    for prefix, group in sorted(prefix_groups.items()):
        splits = sorted({item["split"] for item in group})
        if len(splits) > 1:
            prefix_rows.append({
                "prefix_candidate": prefix,
                "record_count": len(group),
                "splits": ";".join(splits),
                "split_count": len(splits),
                "filenames": ";".join(sorted({item["file_name"] for item in group})),
                "interpretation": "candidate_group_only_source_identity_unverified",
            })

    # Preserve per-record checks, including records without duplicate hashes.
    write_csv(
        output_dir / "image_hash_checks.csv",
        image_checks,
        [
            "split", "image_id", "file_name", "image_path", "image_sha256",
            "manifest_image_sha256", "image_hash_matches_manifest",
            "manifest_label_sha256", "annotation_count_manifest",
            "annotation_count_combined_coco",
            "combined_coco_annotation_signature", "prefix_candidate",
        ],
    )
    write_csv(
        output_dir / "cross_split_duplicate_groups.csv",
        duplicate_groups,
        [
            "duplicate_group_id", "image_sha256", "record_count", "split_count",
            "splits", "filenames", "annotation_consistency_combined_coco",
            "annotation_counts_combined_coco",
        ],
    )
    write_csv(
        output_dir / "cross_split_duplicate_records.csv",
        duplicate_records,
        [
            "duplicate_group_id", "split", "image_id", "file_name", "image_path",
            "image_sha256", "manifest_image_sha256", "image_hash_matches_manifest",
            "manifest_label_sha256", "annotation_count_manifest",
            "annotation_count_combined_coco",
            "combined_coco_annotation_signature",
            "annotation_consistency_combined_coco", "prefix_candidate",
        ],
    )
    write_csv(
        output_dir / "cross_split_prefix_groups.csv",
        prefix_rows,
        ["prefix_candidate", "record_count", "splits", "split_count", "filenames", "interpretation"],
    )
    write_csv(
        output_dir / "original_train_test_annotation_comparison.csv",
        source_comparison,
        [
            "file_name", "train_annotation_count", "test_annotation_count",
            "train_signature", "test_signature", "annotations_identical",
        ],
    )
    write_csv(
        output_dir / "missing_processed_images.csv",
        missing_images,
        ["split", "file_name", "expected_path"],
    )
    write_csv(
        output_dir / "manifest_image_hash_mismatches.csv",
        hash_mismatches,
        ["split", "file_name", "manifest_sha256", "actual_sha256"],
    )

    multi_split_prefix_count = len(prefix_rows)
    summary = {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "audit_type": "read_only_hrsid_duplicate_and_split_conflict_audit",
        "dataset_manifest_path": str(MANIFEST),
        "dataset_manifest_schema_version": manifest.get("schema_version"),
        "manifest_acceptance_flags": manifest.get("acceptance"),
        "record_count_in_manifest": len(records),
        "processed_image_hash_checks_completed": len(image_checks),
        "missing_processed_image_count": len(missing_images),
        "manifest_image_hash_mismatch_count": len(hash_mismatches),
        "cross_split_exact_duplicate_group_count": len(duplicate_groups),
        "cross_split_exact_duplicate_record_count": len(duplicate_records),
        "duplicate_groups_with_different_combined_coco_annotations": sum(
            row["annotation_consistency_combined_coco"] == "different"
            for row in duplicate_groups
        ),
        "duplicate_groups_with_identical_combined_coco_annotations": sum(
            row["annotation_consistency_combined_coco"] == "identical"
            for row in duplicate_groups
        ),
        "duplicate_groups_with_unavailable_combined_coco_annotations": sum(
            row["annotation_consistency_combined_coco"] == "unavailable"
            for row in duplicate_groups
        ),
        "filename_prefix_groups_crossing_splits": multi_split_prefix_count,
        "filename_prefixes_are_proven_source_scene_ids": False,
        "original_train_test_same_filename_comparison_count": len(source_comparison),
        "original_train_test_same_filename_annotation_conflict_count": sum(
            not row["annotations_identical"] for row in source_comparison
        ),
        "source_file_sha256": {
            key: sha256_file(path) for key, path in source_paths.items()
        },
        "script_sha256": sha256_file(Path(__file__)),
        "python_version": sys.version,
        "platform": platform.platform(),
        "output_files": [
            "summary.json",
            "image_hash_checks.csv",
            "cross_split_duplicate_groups.csv",
            "cross_split_duplicate_records.csv",
            "cross_split_prefix_groups.csv",
            "original_train_test_annotation_comparison.csv",
            "missing_processed_images.csv",
            "manifest_image_hash_mismatches.csv",
        ],
        "limitations": [
            "Filename prefixes are candidate grouping keys, not verified acquisition IDs.",
            "Exact image hashes detect byte-identical files, not visually similar or overlapping crops.",
            "Annotation signatures compare category IDs, bbox values and iscrowd; COCO annotation IDs are ignored.",
            "The combined COCO file is used to compare labels for the same filename; disagreements with separate source files require review.",
            "This audit does not authorize training or certify source-scene independence.",
        ],
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print("HRSID DUPLICATE/SPLIT AUDIT COMPLETE")
    print("Output:", output_dir)
    for key in (
        "record_count_in_manifest",
        "processed_image_hash_checks_completed",
        "missing_processed_image_count",
        "manifest_image_hash_mismatch_count",
        "cross_split_exact_duplicate_group_count",
        "cross_split_exact_duplicate_record_count",
        "duplicate_groups_with_different_combined_coco_annotations",
        "duplicate_groups_with_identical_combined_coco_annotations",
        "duplicate_groups_with_unavailable_combined_coco_annotations",
        "filename_prefix_groups_crossing_splits",
        "original_train_test_same_filename_comparison_count",
        "original_train_test_same_filename_annotation_conflict_count",
    ):
        print(f"{key}: {summary[key]}")
    print("Training authorization unchanged; no dataset files modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
