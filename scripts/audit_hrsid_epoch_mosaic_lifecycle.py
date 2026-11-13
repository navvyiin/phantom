import hashlib
import inspect
import json
from pathlib import Path

import ultralytics
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.models.yolo.detect.train import DetectionTrainer

ROOT = Path(r"D:\phantom_v2")
OUT_DIR = ROOT / "artifacts" / "validation" / "hrsid_pipeline_audit_20261016"
OUT_FILE = OUT_DIR / "epoch_mosaic_lifecycle_source.json"


def capture(obj):
    try:
        source = inspect.getsource(obj)
        return {
            "available": True,
            "signature": str(inspect.signature(obj)),
            "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
            "source": source,
        }
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


def main():
    methods = {
        "BaseTrainer._do_train": capture(BaseTrainer._do_train),
        "BaseTrainer._close_dataloader_mosaic": capture(
            BaseTrainer._close_dataloader_mosaic
        ),
        "BaseTrainer._setup_train": capture(BaseTrainer._setup_train),
        "DetectionTrainer._close_dataloader_mosaic": capture(
            DetectionTrainer._close_dataloader_mosaic
        ),
    }

    report = {
        "ultralytics_version": ultralytics.__version__,
        "methods": methods,
        "historical_run": {
            "epochs": 1,
            "mosaic": 1.0,
            "close_mosaic": 10,
            "note": "These values come from the previously audited saved training arguments.",
        },
        "interpretation_limits": [
            "Installed source establishes control flow but not a historical runtime event by itself.",
            "If saved training logs record a Mosaic closure message, that is additional evidence about the actual run.",
        ],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("EPOCH / MOSAIC LIFECYCLE AUDIT COMPLETE")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"Report: {OUT_FILE}")
    print(f"Report SHA256: {hashlib.sha256(OUT_FILE.read_bytes()).hexdigest()}")

    for name, details in methods.items():
        print(f"\n--- {name} ---")
        print(f"Available: {details.get('available')}")
        print(f"Signature: {details.get('signature', 'n/a')}")
        print(details.get("source", details.get("error", "")))


if __name__ == "__main__":
    main()
