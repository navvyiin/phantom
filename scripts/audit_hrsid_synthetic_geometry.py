from __future__ import annotations

import hashlib
import json
import random
import statistics
from pathlib import Path

import numpy as np
import ultralytics
from ultralytics.data.augment import RandomPerspective
from ultralytics.utils.instance import Instances

ROOT = Path(r"D:\phantom_v2")
OUT_DIR = ROOT / "artifacts" / "validation" / "hrsid_geometry_stress_20261016"
OUT_FILE = OUT_DIR / "synthetic_geometry_stress_report_xyxy_fixed.json"

SEED = 2026
IMAGE_SIZE = 800
TRIALS = 200
BOX_SIZES = [4, 8, 12, 20]

CONDITIONS = {
    "identity": {"translate": 0.0, "scale": 0.0},
    "scale_only": {"translate": 0.0, "scale": 0.5},
    "translation_only": {"translate": 0.1, "scale": 0.0},
    "configured_scale_translation": {"translate": 0.1, "scale": 0.5},
}


def make_labels(box_size: int, position: str) -> dict:
    image = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)

    if position == "centre":
        cx = cy = IMAGE_SIZE / 2
    elif position == "near_edge":
        cx = cy = 2.0 + box_size / 2
    else:
        raise ValueError(position)

    half = box_size / 2
    x1 = max(0.0, cx - half)
    y1 = max(0.0, cy - half)
    x2 = min(float(IMAGE_SIZE), cx + half)
    y2 = min(float(IMAGE_SIZE), cy + half)

    image[int(y1):max(int(y1) + 1, int(y2)),
          int(x1):max(int(x1) + 1, int(x2)), :] = 255

    instances = Instances(
        bboxes=np.array([[
            cx / IMAGE_SIZE,
            cy / IMAGE_SIZE,
            box_size / IMAGE_SIZE,
            box_size / IMAGE_SIZE,
        ]], dtype=np.float32),
        bbox_format="xywh",
        normalized=True,
    )

    return {
        "img": image,
        "instances": instances,
        "cls": np.array([[0]], dtype=np.float32),
    }


def run_trial(condition: str, params: dict, box_size: int,
              position: str, seed: int) -> dict:
    labels = make_labels(box_size, position)

    random.seed(seed)
    np.random.seed(seed)

    transform = RandomPerspective(
        degrees=0.0,
        translate=params["translate"],
        scale=params["scale"],
        shear=0.0,
        perspective=0.0,
        size=(IMAGE_SIZE, IMAGE_SIZE),
    )
    labels = transform(labels)

    instances = labels.get("instances")
    classes = np.asarray(labels.get("cls", []))

    if instances is None or len(instances.bboxes) == 0 or classes.size == 0:
        return {
            "retained": False,
            "width": None,
            "height": None,
            "area": None,
            "centre_x": None,
            "centre_y": None,
            "clipped": None,
        }

    boxes = np.asarray(instances.bboxes).reshape(-1, 4)
    if not np.isfinite(boxes).all():
        raise ValueError("Transform returned non-finite boxes")

    # RandomPerspective.apply_instances returns absolute pixel xyxy boxes.
    x1, y1, x2, y2 = [float(v) for v in boxes[0]]

    width = x2 - x1
    height = y2 - y1
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    if width <= 0 or height <= 0:
        return {
            "retained": False,
            "width": None,
            "height": None,
            "area": None,
            "centre_x": None,
            "centre_y": None,
            "clipped": None,
        }

    clipped = (
        x1 < -1e-4 or y1 < -1e-4
        or x2 > IMAGE_SIZE + 1e-4
        or y2 > IMAGE_SIZE + 1e-4
    )

    return {
        "retained": True,
        "width": width,
        "height": height,
        "area": width * height,
        "centre_x": cx,
        "centre_y": cy,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "clipped": bool(clipped),
    }


def median_or_none(values):
    return float(statistics.median(values)) if values else None


def summarize(rows: list[dict]) -> dict:
    retained = [r for r in rows if r["retained"]]
    widths = [r["width"] for r in retained]
    heights = [r["height"] for r in retained]
    areas = [r["area"] for r in retained]

    return {
        "trials": len(rows),
        "retained_count": len(retained),
        "removed_count": len(rows) - len(retained),
        "retention_fraction": len(retained) / len(rows) if rows else None,
        "clipped_count_among_retained": sum(r["clipped"] for r in retained),
        "median_width_px": median_or_none(widths),
        "median_height_px": median_or_none(heights),
        "median_area_px2": median_or_none(areas),
        "minimum_retained_width_px": min(widths) if widths else None,
        "minimum_retained_height_px": min(heights) if heights else None,
        "maximum_retained_width_px": max(widths) if widths else None,
        "maximum_retained_height_px": max(heights) if heights else None,
    }


def main():
    rows = []

    for condition, params in CONDITIONS.items():
        for box_size in BOX_SIZES:
            for position in ("centre", "near_edge"):
                for trial in range(TRIALS):
                    result = run_trial(
                        condition, params, box_size, position, SEED + trial
                    )
                    rows.append({
                        "condition": condition,
                        "parameters": params,
                        "box_size_px": box_size,
                        "position": position,
                        "trial": trial,
                        "seed": SEED + trial,
                        **result,
                    })

    groups = {}
    for row in rows:
        key = (row["condition"], row["box_size_px"], row["position"])
        groups.setdefault(key, []).append(row)

    summaries = []
    for (condition, box_size, position), group_rows in sorted(groups.items()):
        summaries.append({
            "condition": condition,
            "box_size_px": box_size,
            "position": position,
            **summarize(group_rows),
        })

    identity_rows = [r for r in rows if r["condition"] == "identity"]
    identity_pass = all(
        r["retained"]
        and abs(r["width"] - r["box_size_px"]) < 1e-3
        and abs(r["height"] - r["box_size_px"]) < 1e-3
        for r in identity_rows
    )

    report = {
        "audit": "synthetic_small_target_geometry_stress_test_xyxy_fixed",
        "ultralytics_version": ultralytics.__version__,
        "seed_base": SEED,
        "image_size": IMAGE_SIZE,
        "trials_per_condition_size_position": TRIALS,
        "conditions": CONDITIONS,
        "box_sizes_px": BOX_SIZES,
        "positions": ["centre", "near_edge"],
        "output_box_format": "absolute_pixel_xyxy",
        "identity_control_pass": identity_pass,
        "summary": summaries,
        "trial_count": len(rows),
        "interpretation_limits": [
            "Synthetic boxes do not represent a measured HRSID target-size distribution.",
            "This tests RandomPerspective scale and translation only, not Mosaic or the full training pipeline.",
            "Retention rates are not real-scene recall or model performance.",
            "The transform output is interpreted as absolute pixel xyxy, verified by the minimal one-box diagnostic.",
        ],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    digest = hashlib.sha256(OUT_FILE.read_bytes()).hexdigest()

    print("SYNTHETIC GEOMETRY AUDIT COMPLETE")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"Trials: {len(rows)}")
    print(f"Identity control: {'PASS' if identity_pass else 'FAIL'}")
    print(f"Report: {OUT_FILE}")
    print(f"Report SHA256: {digest}")
    print("\nRetention and median dimensions:")
    for item in summaries:
        print(
            f"{item['condition']:30s} "
            f"box={item['box_size_px']:2d}px "
            f"position={item['position']:9s} "
            f"retained={item['retained_count']:3d}/{item['trials']:3d} "
            f"median_w={item['median_width_px']} "
            f"median_h={item['median_height_px']} "
            f"clipped={item['clipped_count_among_retained']}"
        )

    if not identity_pass:
        raise RuntimeError("Identity control failed; reject transformed results.")


if __name__ == "__main__":
    main()
