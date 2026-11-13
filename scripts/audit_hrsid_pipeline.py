import hashlib
import importlib
import inspect
import json
from pathlib import Path

from ultralytics import YOLO
import ultralytics
import ultralytics.data.augment as augment

ROOT = Path(r"D:\phantom_v2")
HSV_REPORT = ROOT / "artifacts" / "validation" / "hrsid_augmentation_audit_20261016" / "reproducible_hsv_audit.json"
CHECKPOINT = ROOT / "runs" / "phantom-detection" / "hrsid-smoke-1epoch" / "weights" / "best.pt"
OUT_DIR = ROOT / "artifacts" / "validation" / "hrsid_pipeline_audit_20261016"
OUT_FILE = OUT_DIR / "pipeline_source_and_config_audit.json"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_info(obj):
    try:
        src = inspect.getsource(obj)
        return {
            "module": getattr(obj, "__module__", None),
            "qualname": getattr(obj, "__qualname__", repr(obj)),
            "sha256": hashlib.sha256(src.encode()).hexdigest(),
            "source": src,
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def find_transform(name):
    # Search the installed augmentation module first, then likely modules.
    for module_name in (
        "ultralytics.data.augment",
        "ultralytics.data.dataset",
        "ultralytics.utils",
    ):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        obj = getattr(module, name, None)
        if obj is not None:
            return obj, module_name
    return None, None


def main():
    if not HSV_REPORT.is_file():
        raise FileNotFoundError(HSV_REPORT)
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    hsv = json.loads(HSV_REPORT.read_text(encoding="utf-8"))

    # Read metadata from the existing checkpoint; do not train.
    model = YOLO(str(CHECKPOINT))
    overrides = dict(model.overrides)

    relevant_keys = [
        "task", "model", "pretrained", "epochs", "imgsz", "batch", "seed",
        "deterministic", "hsv_h", "hsv_s", "hsv_v", "degrees", "translate",
        "scale", "shear", "perspective", "flipud", "fliplr", "mosaic",
        "mixup", "cutmix", "copy_paste", "auto_augment", "erasing", "bgr",
        "rect", "close_mosaic", "multi_scale", "augment",
    ]
    saved_args = {
        key: overrides.get(key, "<not stored in model.overrides>")
        for key in relevant_keys
    }

    requested_names = [
        "v8_transforms",
        "Mosaic",
        "RandomPerspective",
        "RandomFlip",
        "RandomHSV",
        "Albumentations",
        "Format",
        "LetterBox",
        "CopyPaste",
        "MixUp",
        "CutMix",
    ]

    source = {}
    for name in requested_names:
        obj, module_name = find_transform(name)
        if obj is None:
            source[name] = {"available": False}
        else:
            details = source_info(obj)
            details["available"] = True
            details["found_in_module"] = module_name
            source[name] = details

    # Report related symbols actually present in this installed augmentation module.
    augmentation_symbols = sorted(
        name for name in dir(augment)
        if any(term in name.lower() for term in (
            "augment", "mosaic", "perspective", "hsv", "flip",
            "copy", "mixup", "cutmix", "letterbox", "format"
        ))
    )

    report = {
        "ultralytics_version": ultralytics.__version__,
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": sha256(CHECKPOINT),
        "hsv_report": str(HSV_REPORT),
        "hsv_report_sha256": sha256(HSV_REPORT),
        "hsv_audit_determinism_pass": hsv.get("all_determinism_checks_pass"),
        "saved_training_overrides": saved_args,
        "augmentation_symbols_in_installed_module": augmentation_symbols,
        "augmentation_source": source,
        "interpretation_limits": [
            "Saved overrides describe configured hyperparameters, not how often each stochastic transform was applied.",
            "Source inspection alone does not quantify the impact on ship targets.",
            "Unavailable class names are recorded rather than treated as evidence that a transform was used.",
            "This audit does not retrain or evaluate the checkpoint.",
        ],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    print("PIPELINE AUDIT COMPLETE")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"Checkpoint SHA256: {report['checkpoint_sha256']}")
    print(f"Report: {OUT_FILE}")
    print(f"Report SHA256: {sha256(OUT_FILE)}")
    print("\nSaved training overrides:")
    for key, value in saved_args.items():
        print(f"  {key}: {value}")

    print("\nTransform availability and source hashes:")
    for name, details in source.items():
        print(
            f"  {name}: "
            f"available={details.get('available', False)}, "
            f"source_sha256={details.get('sha256', 'n/a')}"
        )

    print("\nPotentially relevant symbols:")
    print(", ".join(augmentation_symbols))


if __name__ == "__main__":
    main()
