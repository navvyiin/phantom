import hashlib
import inspect
import json
from pathlib import Path

import ultralytics
import ultralytics.data.augment as augment
import ultralytics.models.yolo.detect.train as detect_train
import ultralytics.engine.trainer as engine_trainer

ROOT = Path(r"D:\phantom_v2")
OUT_DIR = ROOT / "artifacts" / "validation" / "hrsid_pipeline_audit_20261016"
OUT_FILE = OUT_DIR / "training_augmentation_code_paths.json"


def source_info(obj):
    if obj is None:
        return {"available": False}
    try:
        source = inspect.getsource(obj)
        return {
            "available": True,
            "module": getattr(obj, "__module__", None),
            "qualname": getattr(obj, "__qualname__", repr(obj)),
            "signature": str(inspect.signature(obj)),
            "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
            "source": source,
        }
    except Exception as exc:
        return {
            "available": True,
            "inspection_error": f"{type(exc).__name__}: {exc}",
        }


def find_named_objects(module, names):
    result = {}
    for name in names:
        obj = getattr(module, name, None)
        result[name] = source_info(obj) if obj is not None else {"available": False}
    return result


def main():
    names = [
        "v8_transforms",
        "RandomPerspective",
        "Mosaic",
        "RandomFlip",
        "RandomHSV",
        "Albumentations",
        "CopyPaste",
        "MixUp",
        "CutMix",
        "Format",
    ]

    augment_objects = find_named_objects(augment, names)

    # Inspect detection dataset/trainer methods to see how transforms are wired.
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.models.yolo.detect.train import DetectionTrainer

    dataset_methods = {
        "YOLODataset.build_transforms": source_info(YOLODataset.build_transforms),
        "YOLODataset.close_mosaic": source_info(
            getattr(YOLODataset, "close_mosaic", None)
        ),
        "DetectionTrainer.build_dataset": source_info(
            getattr(DetectionTrainer, "build_dataset", None)
        ),
        "DetectionTrainer.get_dataloader": source_info(
            getattr(DetectionTrainer, "get_dataloader", None)
        ),
        "DetectionTrainer._close_dataloader_mosaic": source_info(
            getattr(DetectionTrainer, "_close_dataloader_mosaic", None)
        ),
        "BaseTrainer._close_dataloader_mosaic": source_info(
            getattr(engine_trainer.BaseTrainer, "_close_dataloader_mosaic", None)
        ),
    }

    # Identify classification-only code paths if present.
    classification_modules = {}
    try:
        import ultralytics.data.augment as augment_module
        for name in ("classify_augmentations", "classify_transforms"):
            classification_modules[name] = source_info(
                getattr(augment_module, name, None)
            )
    except Exception as exc:
        classification_modules["error"] = str(exc)

    report = {
        "ultralytics_version": ultralytics.__version__,
        "augmentation_module": augment_objects,
        "detection_pipeline_methods": dataset_methods,
        "classification_pipeline_methods": classification_modules,
        "interpretation_limits": [
            "Source inspection establishes reachable code paths, not which random branches were taken for each training batch.",
            "The training configuration and run logs are needed to establish runtime settings.",
            "No training, validation, checkpoint loading, or dataset mutation is performed.",
        ],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    digest = hashlib.sha256(OUT_FILE.read_bytes()).hexdigest()

    print("AUGMENTATION CODE-PATH AUDIT COMPLETE")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"Report: {OUT_FILE}")
    print(f"Report SHA256: {digest}")

    print("\nRelevant augmentation classes/functions:")
    for name, details in augment_objects.items():
        print(
            f"  {name}: available={details.get('available', False)}, "
            f"signature={details.get('signature', 'n/a')}, "
            f"source_sha256={details.get('source_sha256', 'n/a')}"
        )

    print("\nDetection pipeline methods:")
    for name, details in dataset_methods.items():
        print(
            f"  {name}: available={details.get('available', False)}, "
            f"signature={details.get('signature', 'n/a')}, "
            f"source_sha256={details.get('source_sha256', 'n/a')}"
        )

    print("\nClassification pipeline methods:")
    for name, details in classification_modules.items():
        print(
            f"  {name}: available={details.get('available', False)}, "
            f"signature={details.get('signature', 'n/a')}, "
            f"source_sha256={details.get('source_sha256', 'n/a')}"
        )


if __name__ == "__main__":
    main()
