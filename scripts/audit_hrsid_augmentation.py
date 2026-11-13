from __future__ import annotations

import hashlib
import json
import random
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import ultralytics
from ultralytics.data.augment import RandomHSV

ROOT = Path(r"D:\phantom_v2")
IMAGE_DIR = ROOT / "data" / "processed" / "hrsid_yolo_aabb_seed2026" / "images" / "train"
OUT_DIR = ROOT / "artifacts" / "validation" / "hrsid_augmentation_audit_20261015"
SEED = 2026
SAMPLE_COUNT = 12

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def stats(image: np.ndarray) -> dict:
    channels_equal = bool(
        image.ndim == 3
        and np.array_equal(image[..., 0], image[..., 1])
        and np.array_equal(image[..., 1], image[..., 2])
    )
    gray = image[..., 0] if image.ndim == 3 else image
    return {
        "shape": list(image.shape),
        "dtype": str(image.dtype),
        "channel_equality": channels_equal,
        "percentiles": {
            str(p): float(v)
            for p, v in zip(
                [0, 1, 5, 25, 50, 75, 95, 99, 100],
                np.percentile(gray, [0, 1, 5, 25, 50, 75, 95, 99, 100]),
            )
        },
        "mean": float(np.mean(gray)),
        "std": float(np.std(gray)),
    }

def main() -> int:
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Training image directory not found: {IMAGE_DIR}")

    files = sorted(IMAGE_DIR.glob("*.jpg"))
    if not files:
        files = sorted(IMAGE_DIR.glob("*.jpeg"))
    if not files:
        raise FileNotFoundError(f"No JPG/JPEG images found in {IMAGE_DIR}")

    # Deterministic, evenly spaced sample from the sorted training inventory.
    count = min(SAMPLE_COUNT, len(files))
    indices = np.linspace(0, len(files) - 1, count, dtype=int)
    selected = [files[int(i)] for i in indices]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = []

    for path in selected:
        with Image.open(path) as im:
            original = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()

        variants = {"original": original.copy()}

        # Run the HSV transform with a reset Python RNG for reproducibility.
        random.seed(SEED)
        hsv_labels = {"img": original.copy()}
        RandomHSV(hgain=0.015, sgain=0.7, vgain=0.4)(hsv_labels)
        variants["hsv_current_settings"] = hsv_labels["img"]

        for name, transformed in variants.items():
            changed = (
                np.zeros(original.shape[:2], dtype=bool)
                if name == "original"
                else np.any(transformed != original, axis=2)
            )
            records.append({
                "file_name": path.name,
                "source_sha256": sha256_file(path),
                "variant": name,
                "seed": SEED,
                "changed_pixel_fraction": float(np.mean(changed)),
                "statistics": stats(transformed),
            })

    report = {
        "schema_version": 1,
        "audit": "HRSID single-transform intensity audit",
        "ultralytics_version": ultralytics.__version__,
        "seed": SEED,
        "sample_selection": "Evenly spaced indices from sorted training JPG inventory",
        "sample_count": len(selected),
        "training_image_count": len(files),
        "image_directory": str(IMAGE_DIR),
        "variants": [
            "original",
            "hsv_current_settings",
        ],
        "records": records,
        "limitations": [
            "This audit measures the HSV transform only; it does not measure the full training pipeline.",
            "Mosaic, geometric augmentation, RandAugment and erasing require separate controlled tests.",
            "The sample is not an independent-scene evaluation.",
            "The original SAR-to-JPG intensity mapping remains unknown.",
        ],
    }

    report_path = OUT_DIR / "augmentation_intensity_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("AUDIT COMPLETE")
    print("Ultralytics:", ultralytics.__version__)
    print("Images sampled:", len(selected), "of", len(files))
    print("Report:", report_path)
    print("Report SHA256:", sha256_file(report_path))
    print()
    for name in ("original", "hsv_current_settings"):
        subset = [r for r in records if r["variant"] == name]
        changed_values = [r["changed_pixel_fraction"] for r in subset]
        medians = [r["statistics"]["percentiles"]["50"] for r in subset]
        print(name)
        print("  median changed-pixel fraction:", statistics.median(changed_values))
        print("  median of image medians:", statistics.median(medians))

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
