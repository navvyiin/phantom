from __future__ import annotations

import hashlib
import inspect
import json
import platform
import random
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np
import ultralytics
from ultralytics.data.augment import RandomHSV

ROOT = Path(r"D:\phantom_v2")
IMAGE_DIR = ROOT / "data" / "processed" / "hrsid_yolo_aabb_seed2026" / "images" / "train"
OUT_DIR = ROOT / "artifacts" / "validation" / "hrsid_augmentation_audit_20261016"
REPORT_PATH = OUT_DIR / "reproducible_hsv_audit.json"
SEED = 2026
SAMPLE_COUNT = 12
SETTINGS = {"hgain": 0.015, "sgain": 0.7, "vgain": 0.4}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_details(obj):
    try:
        source = inspect.getsource(obj)
        return {
            "name": getattr(obj, "__qualname__", getattr(obj, "__name__", str(obj))),
            "module": getattr(obj, "__module__", None),
            "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
            "source": source,
        }
    except (OSError, TypeError) as exc:
        return {"name": str(obj), "source_unavailable": str(exc)}


def image_stats(original: np.ndarray, transformed: np.ndarray) -> dict:
    changed = np.any(original != transformed, axis=2)
    absdiff = np.abs(
        original.astype(np.int16) - transformed.astype(np.int16)
    )
    original_gray = original[:, :, 0]
    transformed_gray = transformed[:, :, 0]

    return {
        "changed_pixel_fraction": float(np.mean(changed)),
        "mean_absolute_channel_difference": float(np.mean(absdiff)),
        "median_absolute_channel_difference": float(np.median(absdiff)),
        "original_percentiles": {
            str(p): float(np.percentile(original_gray, p))
            for p in [0, 1, 5, 25, 50, 75, 95, 99, 100]
        },
        "transformed_percentiles": {
            str(p): float(np.percentile(transformed_gray, p))
            for p in [0, 1, 5, 25, 50, 75, 95, 99, 100]
        },
        "original_mean": float(np.mean(original_gray)),
        "transformed_mean": float(np.mean(transformed_gray)),
        "original_std": float(np.std(original_gray)),
        "transformed_std": float(np.std(transformed_gray)),
        "original_channels_identical": bool(
            np.array_equal(original[:, :, 0], original[:, :, 1])
            and np.array_equal(original[:, :, 1], original[:, :, 2])
        ),
        "transformed_channels_identical": bool(
            np.array_equal(transformed[:, :, 0], transformed[:, :, 1])
            and np.array_equal(transformed[:, :, 1], transformed[:, :, 2])
        ),
    }


def apply_hsv(image: np.ndarray, settings: dict, seed: int) -> np.ndarray:
    # RandomHSV in this Ultralytics implementation uses NumPy's RNG.
    # Seed both generators so the audit remains robust to implementation details.
    random.seed(seed)
    np.random.seed(seed)
    transform = RandomHSV(**settings)
    labels = {"img": image.copy()}
    result = transform(labels)
    return result["img"].copy()


def summarize(rows: list[dict]) -> dict:
    keys = [
        "changed_pixel_fraction",
        "mean_absolute_channel_difference",
        "median_absolute_channel_difference",
        "original_mean",
        "transformed_mean",
        "original_std",
        "transformed_std",
    ]
    result = {"image_count": len(rows)}
    for key in keys:
        values = [row[key] for row in rows]
        result[key] = {
            "median": float(statistics.median(values)),
            "mean": float(statistics.mean(values)),
            "min": float(min(values)),
            "max": float(max(values)),
        }
    result["all_original_channels_identical"] = all(
        row["original_channels_identical"] for row in rows
    )
    result["all_transformed_channels_identical"] = all(
        row["transformed_channels_identical"] for row in rows
    )
    return result


def main() -> None:
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Training image directory not found: {IMAGE_DIR}")

    image_paths = sorted(IMAGE_DIR.glob("*.jpg"))
    if len(image_paths) < SAMPLE_COUNT:
        raise RuntimeError(
            f"Expected at least {SAMPLE_COUNT} JPGs, found {len(image_paths)}"
        )

    # Deterministic, evenly spaced sample from the sorted image list.
    indices = np.linspace(
        0, len(image_paths) - 1, SAMPLE_COUNT, dtype=int
    ).tolist()
    selected = [image_paths[i] for i in indices]

    variants = {
        "full_current_hsv": SETTINGS,
        "brightness_only": {"hgain": 0.0, "sgain": 0.0, "vgain": SETTINGS["vgain"]},
        "hue_saturation_only": {"hgain": SETTINGS["hgain"], "sgain": SETTINGS["sgain"], "vgain": 0.0},
        "hue_only": {"hgain": SETTINGS["hgain"], "sgain": 0.0, "vgain": 0.0},
        "saturation_only": {"hgain": 0.0, "sgain": SETTINGS["sgain"], "vgain": 0.0},
        "disabled": {"hgain": 0.0, "sgain": 0.0, "vgain": 0.0},
    }

    per_variant = {name: [] for name in variants}
    determinism_checks = []
    image_manifest = []

    for path in selected:
        original = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if original is None:
            raise RuntimeError(f"OpenCV could not read image: {path}")

        if original.dtype != np.uint8 or original.ndim != 3 or original.shape[2] != 3:
            raise RuntimeError(
                f"Unexpected image representation for {path}: "
                f"shape={original.shape}, dtype={original.dtype}"
            )

        image_manifest.append({
            "filename": path.name,
            "sha256": sha256_file(path),
            "shape": list(original.shape),
            "dtype": str(original.dtype),
        })

        for name, settings in variants.items():
            transformed = apply_hsv(original, settings, SEED)
            stats = image_stats(original, transformed)
            per_variant[name].append({"filename": path.name, **stats})

        first = apply_hsv(original, SETTINGS, SEED)
        second = apply_hsv(original, SETTINGS, SEED)
        determinism_checks.append({
            "filename": path.name,
            "same_output_for_same_seed": bool(np.array_equal(first, second)),
            "first_output_sha256": hashlib.sha256(first.tobytes()).hexdigest(),
            "second_output_sha256": hashlib.sha256(second.tobytes()).hexdigest(),
        })

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        from ultralytics.data.augment import (
            Albumentations,
            Mosaic,
            RandAugment,
            RandomPerspective,
            v8_transforms,
        )
        source_audit = {
            "RandomHSV": source_details(RandomHSV),
            "v8_transforms": source_details(v8_transforms),
            "Mosaic": source_details(Mosaic),
            "RandomPerspective": source_details(RandomPerspective),
            "RandAugment": source_details(RandAugment),
            "Albumentations": source_details(Albumentations),
        }
    except Exception as exc:
        source_audit = {
            "inspection_error": f"{type(exc).__name__}: {exc}",
            "RandomHSV": source_details(RandomHSV),
        }

    report = {
        "audit_name": "reproducible_hrsid_hsv_component_audit",
        "seed": SEED,
        "sample_count": SAMPLE_COUNT,
        "sampling_method": "evenly spaced indices from sorted training JPG paths",
        "dataset_image_count": len(image_paths),
        "image_directory": str(IMAGE_DIR),
        "ultralytics_version": ultralytics.__version__,
        "python_version": sys.version,
        "platform": platform.platform(),
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "settings": SETTINGS,
        "variants": {
            name: {
                "settings": variants[name],
                "summary": summarize(rows),
                "per_image": rows,
            }
            for name, rows in per_variant.items()
        },
        "determinism_checks": determinism_checks,
        "all_determinism_checks_pass": all(
            row["same_output_for_same_seed"] for row in determinism_checks
        ),
        "sample_manifest": image_manifest,
        "ultralytics_source": source_audit,
        "interpretation_limits": [
            "This audits isolated transforms on a small deterministic sample, not the frequency of transforms during training.",
            "Pixel change is not equivalent to a change in detection quality.",
            "The hue/saturation result applies to the sampled grayscale-replicated images.",
            "The audit does not establish the original radiometric transformation used to create HRSID JPGs.",
        ],
    }

    REPORT_PATH.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print("AUDIT COMPLETE")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"Images sampled: {len(selected)} of {len(image_paths)}")
    print(f"Report: {REPORT_PATH}")
    print(f"Report SHA256: {sha256_file(REPORT_PATH)}")
    print(
        "Same-seed determinism:",
        "PASS" if report["all_determinism_checks_pass"] else "FAIL",
    )

    for name, variant in report["variants"].items():
        summary = variant["summary"]
        print(f"\n{name}")
        print(
            "  median changed-pixel fraction:",
            summary["changed_pixel_fraction"]["median"],
        )
        print(
            "  median absolute channel difference:",
            summary["median_absolute_channel_difference"]["median"],
        )
        print(
            "  median original image mean:",
            summary["original_mean"]["median"],
        )
        print(
            "  median transformed image mean:",
            summary["transformed_mean"]["median"],
        )
        print(
            "  all output channels identical:",
            summary["all_transformed_channels_identical"],
        )


if __name__ == "__main__":
    main()
