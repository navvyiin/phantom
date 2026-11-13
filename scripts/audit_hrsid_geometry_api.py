import hashlib
import inspect
import json
from pathlib import Path

import ultralytics
from ultralytics.data.augment import Mosaic, RandomPerspective, RandomFlip
from ultralytics.data.dataset import YOLODataset
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.models.yolo.detect.train import DetectionTrainer

ROOT = Path(r"D:\phantom_v2")
OUT_DIR = ROOT / "artifacts" / "validation" / "hrsid_pipeline_audit_20261016"
OUT_FILE = OUT_DIR / "geometry_api_and_mosaic_lifecycle.json"


def capture(name, obj):
    if obj is None:
        return {"available": False}
    try:
        src = inspect.getsource(obj)
        return {
            "available": True,
            "signature": str(inspect.signature(obj)),
            "source_sha256": hashlib.sha256(src.encode()).hexdigest(),
            "source": src,
        }
    except Exception as exc:
        return {"available": True, "error": f"{type(exc).__name__}: {exc}"}


def main():
    from ultralytics.utils.instance import Instances

    items = {
        "Mosaic.__call__": capture("Mosaic.__call__", Mosaic.__call__),
        "RandomPerspective.__call__": capture(
            "RandomPerspective.__call__", RandomPerspective.__call__
        ),
        "RandomFlip.__call__": capture("RandomFlip.__call__", RandomFlip.__call__),
        "YOLODataset.build_transforms": capture(
            "YOLODataset.build_transforms", YOLODataset.build_transforms
        ),
        "YOLODataset.close_mosaic": capture(
            "YOLODataset.close_mosaic", YOLODataset.close_mosaic
        ),
        "DetectionTrainer._close_dataloader_mosaic": capture(
            "DetectionTrainer._close_dataloader_mosaic",
            getattr(DetectionTrainer, "_close_dataloader_mosaic", None),
        ),
        "BaseTrainer._close_dataloader_mosaic": capture(
            "BaseTrainer._close_dataloader_mosaic",
            getattr(BaseTrainer, "_close_dataloader_mosaic", None),
        ),
        "Instances": capture("Instances", Instances),
        "Instances.__init__": capture("Instances.__init__", Instances.__init__),
        "Instances.convert_bbox": capture(
            "Instances.convert_bbox", Instances.convert_bbox
        ),
        "Instances.denormalize": capture(
            "Instances.denormalize", Instances.denormalize
        ),
    }

    report = {
        "ultralytics_version": ultralytics.__version__,
        "items": items,
        "limits": [
            "Source describes installed implementation, not which random transforms were realized during the historical run.",
            "The synthetic geometry audit will use these APIs without reading or changing training data.",
        ],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    digest = hashlib.sha256(OUT_FILE.read_bytes()).hexdigest()

    print("GEOMETRY API AUDIT COMPLETE")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"Report: {OUT_FILE}")
    print(f"Report SHA256: {digest}")
    print("\nAvailable APIs:")
    for name, details in items.items():
        print(
            f"  {name}: available={details.get('available', False)}, "
            f"signature={details.get('signature', 'n/a')}, "
            f"source_sha256={details.get('source_sha256', 'n/a')}"
        )

    print("\nMosaic shutdown source:")
    for name in (
        "YOLODataset.close_mosaic",
        "DetectionTrainer._close_dataloader_mosaic",
        "BaseTrainer._close_dataloader_mosaic",
    ):
        details = items[name]
        print(f"\n--- {name} ---")
        print(details.get("source", details.get("error", "Unavailable")))


if __name__ == "__main__":
    main()
