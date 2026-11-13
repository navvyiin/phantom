from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed/hrsid_yolo_aabb_seed2026"
COCO_PATH = ROOT / "data/raw/hrsid_jpg/HRSID_JPG/annotations/train_test2017.json"
OUT_ROOT = ROOT / "artifacts/validation"

VAL_NAME = "P0115_4200_5000_9000_9800.jpg"
TEST_NAME = "P0116_4200_5000_9000_9800.jpg"

UNRESOLVED = [
    ("validation_named", 11),
    ("validation_named", 14),
    ("validation_named", 18),
    ("validation_named", 22),
    ("validation_named", 24),
    ("test_named", 1),
    ("test_named", 3),
    ("test_named", 17),
]

MARGIN = 64
UPSCALE = 2
CELL_W = 480
CELL_H = 400


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_annotations(coco: dict, filename: str) -> list[dict]:
    images = [im for im in coco["images"] if im.get("file_name") == filename]
    if len(images) != 1:
        raise ValueError(f"Expected one COCO image for {filename}; found {len(images)}")
    image_id = images[0]["id"]
    return [
        ann for ann in coco["annotations"]
        if ann.get("image_id") == image_id
    ]


def xyxy(ann: dict) -> tuple[float, float, float, float]:
    x, y, w, h = map(float, ann["bbox"])
    return x, y, x + w, y + h


def draw_box(
    draw: ImageDraw.ImageDraw,
    ann: dict,
    crop_x: int,
    crop_y: int,
    scale: int,
    color: str,
    label: str,
    width: int = 2,
) -> None:
    x1, y1, x2, y2 = xyxy(ann)
    coords = (
        round((x1 - crop_x) * scale),
        round((y1 - crop_y) * scale),
        round((x2 - crop_x) * scale),
        round((y2 - crop_y) * scale),
    )
    draw.rectangle(coords, outline=color, width=width)
    draw.text((coords[0], max(0, coords[1] - 12)), label, fill=color)


def main() -> None:
    if not COCO_PATH.is_file():
        raise FileNotFoundError(COCO_PATH)

    coco = json.loads(COCO_PATH.read_text(encoding="utf-8"))
    val_path = PROCESSED / "images/val" / VAL_NAME
    test_path = PROCESSED / "images/test" / TEST_NAME

    if not val_path.is_file() or not test_path.is_file():
        raise FileNotFoundError("One or both duplicate image files are missing.")

    val_hash = sha256_file(val_path)
    test_hash = sha256_file(test_path)
    if val_hash != test_hash:
        raise ValueError("Image bytes differ; refusing duplicate-pair review.")

    val_anns = load_annotations(coco, VAL_NAME)
    test_anns = load_annotations(coco, TEST_NAME)

    if len(val_anns) != 26 or len(test_anns) != 24:
        raise ValueError(
            f"Unexpected annotation counts: validation={len(val_anns)}, "
            f"test={len(test_anns)}"
        )

    base = Image.open(val_path).convert("RGB")
    if base.size != (800, 800):
        raise ValueError(f"Unexpected image dimensions: {base.size}")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = OUT_ROOT / f"hrsid_unresolved_box_review_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    font = ImageFont.load_default()
    cards = []
    records = []

    for side, ann_number in UNRESOLVED:
        source_anns = val_anns if side == "validation_named" else test_anns
        other_anns = test_anns if side == "validation_named" else val_anns
        target = source_anns[ann_number - 1]

        x1, y1, x2, y2 = xyxy(target)
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        left = max(0, int(cx) - MARGIN)
        top = max(0, int(cy) - MARGIN)
        right = min(800, int(cx) + MARGIN)
        bottom = min(800, int(cy) + MARGIN)

        crop = base.crop((left, top, right, bottom))
        crop = crop.resize(
            (crop.width * UPSCALE, crop.height * UPSCALE),
            Image.Resampling.NEAREST,
        )
        draw = ImageDraw.Draw(crop)

        # Draw the opposite annotation set first, then the source set.
        for i, ann in enumerate(other_anns, start=1):
            bx1, by1, bx2, by2 = xyxy(ann)
            if bx2 < left or bx1 > right or by2 < top or by1 > bottom:
                continue
            other_color = "red" if side == "validation_named" else "lime"
            draw_box(draw, ann, left, top, UPSCALE, other_color, f"O{i}")

        for i, ann in enumerate(source_anns, start=1):
            bx1, by1, bx2, by2 = xyxy(ann)
            if bx2 < left or bx1 > right or by2 < top or by1 > bottom:
                continue
            source_color = "lime" if side == "validation_named" else "red"
            draw_box(draw, ann, left, top, UPSCALE, source_color, f"S{i}")

        # Highlight the unresolved box in yellow.
        draw_box(
            draw, target, left, top, UPSCALE, "yellow",
            f"UNRESOLVED {side} #{ann_number}", width=3,
        )

        title = f"{side} annotation #{ann_number}"
        card = Image.new("RGB", (CELL_W, CELL_H), "black")
        card_draw = ImageDraw.Draw(card)
        card_draw.text((8, 8), title, fill="white", font=font)
        card_draw.text((8, 24), f"bbox xywh: {target['bbox']}", fill="yellow", font=font)

        available_w = CELL_W - 16
        available_h = CELL_H - 56
        crop.thumbnail((available_w, available_h), Image.Resampling.NEAREST)
        paste_x = (CELL_W - crop.width) // 2
        paste_y = 48 + (available_h - crop.height) // 2
        card.paste(crop, (paste_x, paste_y))

        filename = f"{side}_annotation_{ann_number:02d}.png"
        card_path = out_dir / filename
        card.save(card_path)
        cards.append(card)

        records.append({
            "side": side,
            "annotation_number": ann_number,
            "bbox_xywh": ",".join(str(v) for v in target["bbox"]),
            "source_image_sha256": val_hash,
            "crop_bounds_xyxy": f"{left},{top},{right},{bottom}",
            "review_image": filename,
            "adjudication_status": "unreviewed",
        })

    columns = 2
    rows = (len(cards) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * CELL_W, rows * CELL_H), "black")
    for i, card in enumerate(cards):
        sheet.paste(card, ((i % columns) * CELL_W, (i // columns) * CELL_H))

    sheet_path = out_dir / "unresolved_annotations_contact_sheet.png"
    sheet.save(sheet_path)

    csv_path = out_dir / "unresolved_annotations_review.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "review_type": "read_only_unresolved_duplicate_annotation_review",
        "source_image_sha256": val_hash,
        "validation_annotation_count": len(val_anns),
        "test_annotation_count": len(test_anns),
        "unresolved_box_count": len(records),
        "colors": {
            "green": "validation annotation",
            "red": "test annotation",
            "yellow": "currently reviewed unresolved box",
        },
        "outputs": [
            sheet_path.name,
            csv_path.name,
            *[f"{r['side']}_annotation_{r['annotation_number']:02d}.png"
              for r in records],
        ],
        "limitations": [
            "These are visual aids, not annotation adjudications.",
            "The current unmatched status depends on greedy IoU matching at 0.5.",
            "No source images, labels, or manifests were modified.",
            "Training remains unauthorized.",
        ],
    }
    (out_dir / "review_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print("UNRESOLVED BOX REVIEW GENERATED")
    print(f"Output directory: {out_dir}")
    print(f"Contact sheet: {sheet_path}")
    print(f"Review table: {csv_path}")
    print(f"Individual cards: {len(cards)}")
    print("Source images, labels, and manifests modified: NO")
    print("Training authorized: NO")


if __name__ == "__main__":
    main()
