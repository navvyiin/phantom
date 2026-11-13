from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
COCO_PATH = ROOT / "data/raw/hrsid_jpg/HRSID_JPG/annotations/train_test2017.json"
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


def get_annotations(coco: dict, filename: str) -> tuple[dict, list[dict]]:
    matches = [
        image for image in coco["images"]
        if image.get("file_name") == filename
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one COCO image for {filename}; found {len(matches)}"
        )
    image_info = matches[0]
    annotations = [
        ann for ann in coco["annotations"]
        if ann.get("image_id") == image_info["id"]
    ]
    return image_info, annotations


def draw_boxes(
    image: Image.Image,
    annotations: list[dict],
    color: str,
    label_prefix: str,
) -> Image.Image:
    result = image.copy()
    draw = ImageDraw.Draw(result)
    font = ImageFont.load_default()

    for index, ann in enumerate(annotations, start=1):
        x, y, width, height = map(float, ann["bbox"])
        x2, y2 = x + width, y + height
        draw.rectangle((x, y, x2, y2), outline=color, width=2)
        draw.text(
            (max(0, x), max(0, y - 11)),
            f"{label_prefix}{index}",
            fill=color,
            font=font,
        )
    return result


def main() -> None:
    if not COCO_PATH.is_file():
        raise FileNotFoundError(COCO_PATH)

    coco = json.loads(COCO_PATH.read_text(encoding="utf-8"))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = OUT_ROOT / f"hrsid_duplicate_visual_review_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    report = {
        "review_type": "read_only_duplicate_annotation_visual_review",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_coco": str(COCO_PATH.relative_to(ROOT)),
        "source_coco_sha256": sha256_file(COCO_PATH),
        "pairs": [],
        "color_legend": {
            "green": "annotations for the validation-named image",
            "red": "annotations for the test-named image",
            "yellow": "overlap between the two drawn outlines; not a third label source",
        },
        "limitations": [
            "Visual overlays show annotation differences, not which annotation is correct.",
            "No images or annotations are modified.",
            "This review does not authorize training.",
        ],
    }

    for pair_id, val_name, test_name in PAIRS:
        val_info, val_anns = get_annotations(coco, val_name)
        test_info, test_anns = get_annotations(coco, test_name)

        val_image_path = PROCESSED / "images" / "val" / val_name
        test_image_path = PROCESSED / "images" / "test" / test_name

        if not val_image_path.is_file() or not test_image_path.is_file():
            raise FileNotFoundError(
                f"Processed image missing for {pair_id}: "
                f"{val_image_path} or {test_image_path}"
            )

        val_hash = sha256_file(val_image_path)
        test_hash = sha256_file(test_image_path)
        if val_hash != test_hash:
            raise ValueError(
                f"Image bytes differ for {pair_id}; refusing to compare as exact duplicates."
            )

        base = Image.open(val_image_path).convert("RGB")
        if base.size != (800, 800):
            raise ValueError(f"Unexpected image dimensions for {val_name}: {base.size}")

        val_view = draw_boxes(base, val_anns, "lime", "V")
        test_view = draw_boxes(base, test_anns, "red", "T")

        # Overlay both annotation sets on the same verified image.
        overlay = base.copy()
        draw = ImageDraw.Draw(overlay)
        font = ImageFont.load_default()

        for index, ann in enumerate(val_anns, start=1):
            x, y, w, h = map(float, ann["bbox"])
            draw.rectangle((x, y, x + w, y + h), outline="lime", width=2)
            draw.text((max(0, x), max(0, y - 11)), f"V{index}", fill="lime", font=font)

        for index, ann in enumerate(test_anns, start=1):
            x, y, w, h = map(float, ann["bbox"])
            draw.rectangle((x, y, x + w, y + h), outline="red", width=2)
            draw.text((max(0, x), min(789, y + h)), f"T{index}", fill="red", font=font)

        # Side-by-side comparison, with labels above each panel.
        panel = Image.new("RGB", (1600, 840), "black")
        panel.paste(val_view, (0, 40))
        panel.paste(test_view, (800, 40))
        panel_draw = ImageDraw.Draw(panel)
        panel_draw.text((10, 10), f"GREEN: {val_name} ({len(val_anns)} boxes)", fill="lime")
        panel_draw.text((810, 10), f"RED: {test_name} ({len(test_anns)} boxes)", fill="red")

        panel_path = out_dir / f"{pair_id}_side_by_side.png"
        overlay_path = out_dir / f"{pair_id}_combined_overlay.png"
        panel.save(panel_path)
        overlay.save(overlay_path)

        report["pairs"].append({
            "pair_id": pair_id,
            "validation_filename": val_name,
            "test_filename": test_name,
            "image_sha256": val_hash,
            "image_dimensions": list(base.size),
            "validation_annotation_count": len(val_anns),
            "test_annotation_count": len(test_anns),
            "validation_image_id_in_combined_coco": val_info["id"],
            "test_image_id_in_combined_coco": test_info["id"],
            "side_by_side_image": str(panel_path.relative_to(ROOT)),
            "combined_overlay_image": str(overlay_path.relative_to(ROOT)),
        })

    report_path = out_dir / "visual_review_manifest.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("HRSID DUPLICATE VISUAL REVIEW COMPLETE")
    print(f"Output directory: {out_dir}")
    for pair in report["pairs"]:
        print(f"\n{pair['pair_id']}")
        print(f"  Side by side: {pair['side_by_side_image']}")
        print(f"  Overlay:      {pair['combined_overlay_image']}")
        print(
            f"  Boxes: validation={pair['validation_annotation_count']}, "
            f"test={pair['test_annotation_count']}"
        )
    print("Source images and labels modified: NO")
    print("Training authorized: NO")


if __name__ == "__main__":
    main()
