
from __future__ import annotations

import hashlib
import inspect
import json
from datetime import datetime, timezone
from pathlib import Path
from types import MethodType, SimpleNamespace

import ultralytics
import yaml
from ultralytics.cfg import DEFAULT_CFG
from ultralytics.data.augment import Format
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils import IterableSimpleNamespace


ROOT = Path(r"D:\phantom_v2")
ARGS_PATH = ROOT / "runs" / "phantom-detection" / "hrsid-smoke-1epoch" / "args.yaml"
OUT_DIR = ROOT / "artifacts" / "validation" / "hrsid_pipeline_audit_20261016"
OUT_PATH = OUT_DIR / "transform_rebuild_runtime_test.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe_transform(transform) -> dict:
    result = {
        "class": type(transform).__name__,
        "probability": getattr(transform, "p", None),
    }

    for attr in (
        "degrees", "translate", "scale", "shear", "perspective",
        "hgain", "sgain", "vgain", "direction", "imgsz",
    ):
        value = getattr(transform, attr, None)
        if isinstance(value, (str, int, float, bool)) or value is None:
            result[attr] = value

    nested = getattr(transform, "transforms", None)
    if nested is not None:
        result["children"] = [describe_transform(item) for item in nested]

    pre_transform = getattr(transform, "pre_transform", None)
    if pre_transform is not None:
        result["pre_transform"] = describe_transform(pre_transform)

    return result


def flatten_classes(tree) -> list[str]:
    found = [tree["class"]]
    for child in tree.get("children", []):
        found.extend(flatten_classes(child))
    if "pre_transform" in tree:
        found.extend(flatten_classes(tree["pre_transform"]))
    return found


def main() -> None:
    if not ARGS_PATH.is_file():
        raise FileNotFoundError(ARGS_PATH)

    args = yaml.safe_load(ARGS_PATH.read_text(encoding="utf-8"))
    hyp_values = {**vars(DEFAULT_CFG), **args}

    def make_hyp():
        return IterableSimpleNamespace(**hyp_values)

    # A minimal object for constructing transforms only.
    # No images, labels, model, or dataloader are loaded.
    dataset = SimpleNamespace(
        augment=True,
        rect=bool(args.get("rect", False)),
        imgsz=int(args["imgsz"]),
        cache=args.get("cache", False),
        format_class=Format,
        use_segments=False,
        use_keypoints=False,
        use_obb=False,
        data={"names": {0: "ship"}},
        transforms=None,
        close_mosaic=None,
        build_transforms=None,
    )

    dataset.build_transforms = MethodType(
        YOLODataset.build_transforms, dataset
    )
    dataset.close_mosaic = MethodType(
        YOLODataset.close_mosaic, dataset
    )

    initial_hyp = make_hyp()

    # Catch construction errors explicitly so the report records them.
    try:
        initial_transforms = dataset.build_transforms(initial_hyp)
        initial_tree = describe_transform(initial_transforms)
        initial_error = None
    except Exception as exc:
        initial_tree = None
        initial_error = f"{type(exc).__name__}: {exc}"
        raise RuntimeError(
            "Initial transform construction failed: " + initial_error
        ) from exc

    after_hyp = make_hyp()
    try:
        dataset.close_mosaic(after_hyp)
        after_tree = describe_transform(dataset.transforms)
        close_error = None
    except Exception as exc:
        after_tree = None
        close_error = f"{type(exc).__name__}: {exc}"
        raise RuntimeError(
            "Post-close transform construction failed: " + close_error
        ) from exc

    initial_classes = flatten_classes(initial_tree)
    after_classes = flatten_classes(after_tree)

    checks = {
        "mosaic_probability_zero_after_close": after_hyp.mosaic == 0.0,
        "copy_paste_probability_zero_after_close": after_hyp.copy_paste == 0.0,
        "mixup_probability_zero_after_close": after_hyp.mixup == 0.0,
        "cutmix_probability_zero_after_close": after_hyp.cutmix == 0.0,
        "random_perspective_transform_remains": (
            "RandomPerspective" in after_classes
        ),
        "random_hsv_transform_remains": "RandomHSV" in after_classes,
        "random_flip_transform_remains": "RandomFlip" in after_classes,
        "format_transform_remains": "Format" in after_classes,
    }

    report = {
        "audit_type": "synthetic_transform_rebuild_runtime_test",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "ultralytics_version": ultralytics.__version__,
        "args_yaml": str(ARGS_PATH),
        "args_yaml_sha256": sha256_file(ARGS_PATH),
        "YOLODataset_build_transforms_source": inspect.getsource(
            YOLODataset.build_transforms
        ),
        "YOLODataset_close_mosaic_source": inspect.getsource(
            YOLODataset.close_mosaic
        ),
        "test_scope": (
            "Constructs transform objects using installed YOLODataset "
            "methods and a minimal dataset-shaped object. No image data, "
            "labels, model weights, or training loop are used."
        ),
        "configured_values_before_close": {
            key: getattr(initial_hyp, key, None)
            for key in ("mosaic", "copy_paste", "mixup", "cutmix")
        },
        "hyperparameters_after_close_mosaic": {
            key: getattr(after_hyp, key, None)
            for key in ("mosaic", "copy_paste", "mixup", "cutmix")
        },
        "initial_transform_tree": initial_tree,
        "post_close_transform_tree": after_tree,
        "initial_transform_classes": initial_classes,
        "post_close_transform_classes": after_classes,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "limitations": [
            "This is a transform-construction test, not a historical run replay.",
            "It does not prove which random transforms were applied to each image.",
            "The minimal object does not load the real training dataset.",
            "The result describes the installed Ultralytics version and saved configuration only.",
        ],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print("TRANSFORM REBUILD TEST COMPLETE")
    print(f"Ultralytics: {ultralytics.__version__}")
    print("\nChecks:")
    for name, passed in checks.items():
        print(f"  {name}: {'PASS' if passed else 'FAIL'}")

    print(f"\nAll checks passed: {all(checks.values())}")
    print(f"Report: {OUT_PATH}")
    print(f"Report SHA256: {sha256_file(OUT_PATH)}")


if __name__ == "__main__":
    main()
