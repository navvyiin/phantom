from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw

PROJECT = Path(r"D:\phantom_v2")
SOURCE = PROJECT / "data" / "raw" / "hrsid_jpg" / "HRSID_JPG"
IMAGE_DIR = SOURCE / "JPEGImages"
ANN_DIR = SOURCE / "annotations"
OUT = PROJECT / "artifacts" / "validation" / "hrsid_discrepancy_visual_review"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def by_filename(data):
    images = {item["id"]: item for item in data["images"]}
    anns = {item["file_name"]: [] for item in images.values()}
    for ann in data["annotations"]:
        filename = images[ann["image_id"]]["file_name"]
        anns.setdefault(filename, []).append(ann)
    return anns


def draw_boxes(image: Image.Image, annotations, color, draw: ImageDraw.ImageDraw):
    for ann in annotations:
        x, y, w, h = map(float, ann["bbox"])
        draw.rectangle((x, y, x + w, y + h), outline=color, width=2)
        draw.text((x, max(0, y - 12)), f'{w:g}x{h:g}', fill=color)


def main():
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")
    if OUT.exists():
        raise FileExistsError(
            f"Review output already exists: {OUT}. Inspect it before removing it."
        )

    train_path = ANN_DIR / "train2017.json"
    test_path = ANN_DIR / "test2017.json"
    combined_path = ANN_DIR / "train_test2017.json"
    detail_path = PROJECT / "artifacts" / "validation" / "hrsid_annotation_discrepancy_detail.json"
    for path in (train_path, test_path, combined_path, detail_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    train = load(train_path)
    test = load(test_path)
    combined = load(combined_path)
    details = load(detail_path)
    separate_by_name = by_filename(train)
    separate_by_name.update(by_filename(test))
    combined_by_name = by_filename(combined)

    OUT.mkdir(parents=True)
    rows = []
    for index, item in enumerate(details, start=1):
        filename = item.get("file_name", item.get("image"))
        if not filename:
            raise ValueError(f"Discrepancy record has no filename: {item}")
        image_path = IMAGE_DIR / filename
        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        with Image.open(image_path) as src:
            base = src.convert("RGB")
        left = base.copy()
        right = base.copy()
        left_draw = ImageDraw.Draw(left)
        right_draw = ImageDraw.Draw(right)
        separate_annotations = separate_by_name.get(filename, [])
        combined_annotations = combined_by_name.get(filename, [])
        draw_boxes(left, separate_annotations, (0, 180, 0), left_draw)
        draw_boxes(right, combined_annotations, (220, 0, 180), right_draw)

        panel_w, panel_h = base.size
        header_h = 42
        canvas = Image.new("RGB", (panel_w * 2, panel_h + header_h), "white")
        canvas.paste(left, (0, header_h))
        canvas.paste(right, (panel_w, header_h))
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 10), f"SEPARATE train/test labels: {len(separate_annotations)} boxes",
                  fill=(0, 120, 0))
        draw.text((panel_w + 10, 10), f"COMBINED labels: {len(combined_annotations)} boxes",
                  fill=(180, 0, 140))
        draw.line((panel_w, 0, panel_w, panel_h + header_h), fill=(80, 80, 80), width=2)

        output_name = f"{index:02d}_{Path(filename).stem}.png"
        canvas.save(OUT / output_name)
        rows.append({
            "index": index,
            "file_name": filename,
            "separate_count": len(separate_annotations),
            "combined_count": len(combined_annotations),
            "missing_from_combined": item.get("missing_from_combined",
                                               item.get("annotations_missing_from_combined")),
            "added_in_combined": item.get("added_in_combined",
                                          item.get("annotations_added_in_combined")),
            "review_image": output_name,
            "decision": "",
            "notes": "",
        })

    with (OUT / "review_index.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "purpose": "Human visual comparison of separate train/test and combined HRSID labels",
        "source_annotation_hashes": {
            train_path.name: "b475bd3842b1a26f8f41a90d54406b633a0a8dce0afb2feb5b5a7ea3d77030b0",
            test_path.name: "ca2ec30f30e377aa1667892d0fd69ccb912c09446484478d938525393ea1de7e",
            combined_path.name: "b4805aa29c3a54e580df67687106ccb0e3a181b750fc9fdc830a656037803645",
        },
        "images_for_review": len(rows),
        "overlay_legend": {
            "green": "separate train/test annotation file",
            "magenta": "combined annotation file",
        },
        "warning": (
            "Visual review supports adjudication but does not by "
            "itself establish the authoritative release policy."
        ),
        "review_index": "review_index.csv",
    }
    (OUT / "README.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Visual review generated:", OUT)
    print("Discrepant images:", len(rows))
    print("Open review_index.csv and compare each row's PNG.")
    print(
        "Each PNG shows separate train/test boxes on the left and "
        "combined-file boxes on the right."
    )
    print(
        "Fill decision/notes in the CSV only after visual review; "
        "do not edit the raw annotations."
    )


if __name__ == "__main__":
    main()
