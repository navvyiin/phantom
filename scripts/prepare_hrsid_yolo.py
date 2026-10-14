from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def coco_annotations_by_image(data: dict[str, Any], source_name: str):
    images = data.get("images")
    annotations = data.get("annotations")
    categories = data.get("categories")
    if not isinstance(images, list) or not isinstance(annotations, list):
        raise ValueError(f"{source_name}: missing images or annotations arrays")
    if not isinstance(categories, list) or len(categories) != 1:
        raise ValueError(f"{source_name}: expected exactly one category")
    category = categories[0]
    if category.get("name") != "ship" or category.get("id") != 1:
        raise ValueError(f"{source_name}: expected COCO category id=1, name='ship'")

    image_by_id: dict[int, dict[str, Any]] = {}
    filename_set: set[str] = set()
    for image in images:
        image_id = image.get("id")
        filename = image.get("file_name")
        if not isinstance(image_id, int) or not isinstance(filename, str):
            raise ValueError(f"{source_name}: malformed image record: {image!r}")
        if image_id in image_by_id:
            raise ValueError(f"{source_name}: duplicate image id {image_id}")
        if filename in filename_set:
            raise ValueError(f"{source_name}: duplicate filename {filename}")
        if Path(filename).name != filename:
            raise ValueError(f"{source_name}: unsafe filename {filename!r}")
        image_by_id[image_id] = image
        filename_set.add(filename)

    by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    seen_annotation_ids: set[int] = set()
    for annotation in annotations:
        image_id = annotation.get("image_id")
        annotation_id = annotation.get("id")
        if image_id not in image_by_id:
            raise ValueError(
                f"{source_name}: annotation {annotation_id} references unknown image {image_id}"
            )
        if annotation_id in seen_annotation_ids:
            raise ValueError(f"{source_name}: duplicate annotation id {annotation_id}")
        seen_annotation_ids.add(annotation_id)
        if annotation.get("category_id") != 1:
            raise ValueError(
                f"{source_name}: unexpected category in annotation {annotation_id}"
            )
        by_image[image_id].append(annotation)

    return image_by_id, by_image


def yolo_line(annotation: dict[str, Any], width: int, height: int, source: str) -> str:
    bbox = annotation.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        raise ValueError(f"{source}: annotation {annotation.get('id')} has invalid bbox")
    try:
        x, y, box_width, box_height = map(float, bbox)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source}: non-numeric bbox {bbox!r}") from exc

    if not all(math.isfinite(v) for v in (x, y, box_width, box_height)):
        raise ValueError(f"{source}: non-finite bbox {bbox!r}")
    if x < 0 or y < 0 or box_width <= 0 or box_height <= 0:
        raise ValueError(f"{source}: non-positive or negative bbox {bbox!r}")
    if x + box_width > width or y + box_height > height:
        raise ValueError(
            f"{source}: bbox {bbox!r} exceeds image bounds {width}x{height}"
        )

    xc = (x + box_width / 2.0) / width
    yc = (y + box_height / 2.0) / height
    nw = box_width / width
    nh = box_height / height
    if not all(0.0 <= value <= 1.0 for value in (xc, yc, nw, nh)):
        raise ValueError(f"{source}: normalized bbox outside [0,1]")
    return f"0 {xc:.8f} {yc:.8f} {nw:.8f} {nh:.8f}"


def prepare_dataset(
    source_root: Path,
    manifest_path: Path,
    output_root: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    source_root = source_root.resolve()
    manifest_path = manifest_path.resolve()
    output_root = output_root.resolve()
    image_root = source_root / "JPEGImages"
    annotation_root = source_root / "annotations"

    if not image_root.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_root}")
    required = [
        annotation_root / "train2017.json",
        annotation_root / "test2017.json",
        annotation_root / "train_test2017.json",
        manifest_path,
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required input not found: {path}")
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output already exists: {output_root}. Inspect/remove it or pass --overwrite."
            )
        shutil.rmtree(output_root)

    train_data = load_json(required[0])
    test_data = load_json(required[1])
    combined_data = load_json(required[2])
    manifest = load_json(manifest_path)

    train_images, train_anns = coco_annotations_by_image(train_data, "train2017.json")
    test_images, test_anns = coco_annotations_by_image(test_data, "test2017.json")
    combined_images, combined_anns = coco_annotations_by_image(
        combined_data, "train_test2017.json"
    )

    records = manifest.get("images")
    if not isinstance(records, list):
        raise ValueError("Grouped split manifest has no images list")
    if manifest.get("seed") != 2026:
        raise ValueError(f"Unexpected grouped split seed: {manifest.get('seed')}")
    manifest_by_name: dict[str, dict[str, Any]] = {}
    for record in records:
        filename = record.get("file_name")
        subset = record.get("subset")
        if subset not in {"train", "validation"}:
            raise ValueError(f"Unexpected manifest subset in record: {record!r}")
        if filename in manifest_by_name:
            raise ValueError(f"Duplicate manifest filename: {filename}")
        manifest_by_name[filename] = record

    if set(manifest_by_name) != {item["file_name"] for item in train_images.values()}:
        missing_manifest = sorted(
            {item["file_name"] for item in train_images.values()} - set(manifest_by_name)
        )
        extra_manifest = sorted(
            set(manifest_by_name) - {item["file_name"] for item in train_images.values()}
        )
        raise ValueError(
            "Manifest filenames do not exactly match train2017.json. "
            f"Missing from manifest={missing_manifest[:5]}, extra={extra_manifest[:5]}"
        )

    test_names = {item["file_name"] for item in test_images.values()}
    train_names = set(manifest_by_name)
    if train_names & test_names:
        raise ValueError("Official test filenames overlap with provisional train/validation")
    if len(combined_images) != len(train_images) + len(test_images):
        raise ValueError("Combined COCO image count differs from train + test counts")

    combined_by_name = {item["file_name"]: item for item in combined_images.values()}
    all_names = train_names | test_names
    if set(combined_by_name) != all_names:
        raise ValueError("Combined COCO filenames do not equal separate train/test union")

    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = output_root.with_name(output_root.name + ".staging")
    if staging.exists():
        raise FileExistsError(
            f"Staging directory already exists: {staging}. Inspect it before proceeding."
        )

    split_sources = {
        "train": (train_images, train_anns),
        "val": (train_images, train_anns),
        "test": (test_images, test_anns),
    }
    report: dict[str, Any] = {
        "schema_version": 1,
        "created_utc": datetime.now(UTC).isoformat(),
        "dataset": "HRSID_JPG",
        "task": "axis_aligned_object_detection",
        "class_names": {"0": "ship"},
        "conversion": {
            "source_bbox_format": "COCO [x_min, y_min, width, height]",
            "target_format": (
                "YOLO class x_center y_center width height, "
                "normalized to image dimensions"
            ),
            "category_mapping": {"COCO category id 1 (ship)": 0},
            "box_policy": (
                "Reject non-finite, non-positive, negative, or "
                "out-of-bounds boxes; no clipping."
            ),
            "empty_images": "Create an empty .txt label file.",
            "segmentation": "Ignored; this is axis-aligned detection, not segmentation or OBB.",
        },
        "inputs": {},
        "split_counts": {},
        "annotation_discrepancy_audit": {
            "separate_train_annotations": len(train_data["annotations"]),
            "separate_test_annotations": len(test_data["annotations"]),
            "combined_annotations": len(combined_data["annotations"]),
            "separate_total_annotations": (
                len(train_data["annotations"]) + len(test_data["annotations"])
            ),
            "combined_minus_separate_annotation_count": len(combined_data["annotations"]) - (
                len(train_data["annotations"]) + len(test_data["annotations"])
            ),
            "note": (
                "The combined annotation file is used only for "
                "inventory/discrepancy context; separate train/test "
                "annotations supply labels."
            ),
        },
        "images": [],
        "acceptance": {},
    }

    try:
        for path in required:
            report["inputs"][str(path)] = {"sha256": sha256_file(path)}

        for split in ("train", "val", "test"):
            (staging / "images" / split).mkdir(parents=True, exist_ok=True)
            (staging / "labels" / split).mkdir(parents=True, exist_ok=True)

        subset_records: dict[str, list[dict[str, Any]]] = {
            "train": [r for r in records if r["subset"] == "train"],
            "val": [r for r in records if r["subset"] == "validation"],
            "test": [
                {"file_name": item["file_name"], "image_id": image_id}
                for image_id, item in test_images.items()
            ],
        }

        all_source_names: set[str] = set()
        for split, selected_records in subset_records.items():
            image_index, annotation_index = split_sources[split]
            image_by_name = {item["file_name"]: (image_id, item)
                             for image_id, item in image_index.items()}
            image_count = 0
            annotation_count = 0
            empty_count = 0
            split_records = []

            for record in selected_records:
                filename = record["file_name"]
                if filename in all_source_names:
                    raise ValueError(f"Image assigned more than once: {filename}")
                all_source_names.add(filename)
                if filename not in image_by_name:
                    raise ValueError(f"{filename} is not present in source COCO split")
                image_id, coco_image = image_by_name[filename]
                src_image = image_root / filename
                if not src_image.is_file():
                    raise FileNotFoundError(f"Image missing: {src_image}")

                expected_w = coco_image.get("width")
                expected_h = coco_image.get("height")
                with Image.open(src_image) as im:
                    actual_w, actual_h = im.size
                    im.verify()
                if (actual_w, actual_h) != (expected_w, expected_h):
                    raise ValueError(
                        f"{filename}: actual dimensions {actual_w}x{actual_h}, "
                        f"COCO says {expected_w}x{expected_h}"
                    )

                anns = annotation_index.get(image_id, [])
                lines = [
                    yolo_line(ann, actual_w, actual_h, f"{filename}/annotation={ann.get('id')}")
                    for ann in anns
                ]
                if not lines:
                    empty_count += 1

                dest_image = staging / "images" / split / filename
                dest_label = staging / "labels" / split / f"{Path(filename).stem}.txt"
                shutil.copy2(src_image, dest_image)
                source_hash = sha256_file(src_image)
                output_hash = sha256_file(dest_image)
                if source_hash != output_hash:
                    raise OSError(f"Copy checksum mismatch for {filename}")

                label_text = "\n".join(lines)
                if label_text:
                    label_text += "\n"
                dest_label.write_text(label_text, encoding="utf-8", newline="\n")

                image_count += 1
                annotation_count += len(anns)
                split_records.append({
                    "image_id": image_id,
                    "file_name": filename,
                    "width": actual_w,
                    "height": actual_h,
                    "annotation_count": len(anns),
                    "image_sha256": source_hash,
                    "label_sha256": sha256_file(dest_label),
                    "empty_label": not lines,
                })

            report["split_counts"][split] = {
                "images": image_count,
                "annotations": annotation_count,
                "empty_images": empty_count,
            }
            report["images"].extend(
                {"split": split, **item} for item in split_records
            )

        yaml_text = (
            f"path: {output_root.as_posix()}\n"
            "train: images/train\n"
            "val: images/val\n"
            "test: images/test\n"
            "names:\n"
            "  0: ship\n"
        )
        (staging / "data.yaml").write_text(yaml_text, encoding="utf-8", newline="\n")

        report["acceptance"] = {
            "train_validation_images_match_manifest": (
                report["split_counts"]["train"]["images"]
                + report["split_counts"]["val"]["images"] == len(records)
            ),
            "official_test_kept_separate": True,
            "no_filename_overlap_between_splits": True,
            "all_images_dimension_checked": True,
            "all_copied_images_sha256_verified": True,
            "all_boxes_validated_and_normalized": True,
            "training_authorized": False,
            "source_scene_independence_verified": False,
        }
        if not all(report["acceptance"][key] for key in (
            "train_validation_images_match_manifest",
            "official_test_kept_separate",
            "no_filename_overlap_between_splits",
            "all_images_dimension_checked",
            "all_copied_images_sha256_verified",
            "all_boxes_validated_and_normalized",
        )):
            raise ValueError("Dataset acceptance check failed")

        (staging / "dataset_manifest.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        output_root.parent.mkdir(parents=True, exist_ok=True)
        staging.rename(output_root)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise

    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare HRSID COCO annotations as a reproducible YOLO detection dataset."
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path(r"data/raw/hrsid_jpg/HRSID_JPG"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(r"artifacts/validation/hrsid_provisional_grouped_split_seed2026.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(r"data/processed/hrsid_yolo_aabb_seed2026"),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete an existing output directory before conversion. Use deliberately.",
    )
    args = parser.parse_args()
    try:
        report = prepare_dataset(args.source_root, args.manifest, args.output, args.overwrite)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("HRSID COCO-to-YOLO preparation: PASS")
    print("Output:", args.output.resolve())
    print("data.yaml:", (args.output.resolve() / "data.yaml"))
    print("Manifest:", (args.output.resolve() / "dataset_manifest.json"))
    print("Split counts:")
    for split, counts in report["split_counts"].items():
        print(f"  {split}: {counts}")
    print("Annotation discrepancy audit:", report["annotation_discrepancy_audit"])
    print("Training authorized:", report["acceptance"]["training_authorized"])
    print("Source-scene independence verified:",
          report["acceptance"]["source_scene_independence_verified"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
