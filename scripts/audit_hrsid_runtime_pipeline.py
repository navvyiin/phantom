
from __future__ import annotations

import hashlib
import inspect
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import ultralytics
import yaml
from ultralytics.data.dataset import YOLODataset
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.models.yolo.detect.train import DetectionTrainer


ROOT = Path(r"D:\phantom_v2")
RUN = ROOT / "runs" / "phantom-detection" / "hrsid-smoke-1epoch"
ARGS_PATH = RUN / "args.yaml"
RECORD_PATH = ROOT / "artifacts" / "validation" / "hrsid_smoke_experiment_record.json"
OUT_DIR = ROOT / "artifacts" / "validation" / "hrsid_pipeline_audit_20261016"

OUT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def source_info(obj) -> dict:
    source = inspect.getsource(obj)
    source_file = Path(inspect.getsourcefile(obj)).resolve()
    return {
        "qualified_name": f"{obj.__module__}.{obj.__qualname__}",
        "source_file": str(source_file),
        "source_file_sha256": sha256_file(source_file),
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "source": source,
    }


def main() -> None:
    if not ARGS_PATH.is_file():
        raise FileNotFoundError(f"Training args not found: {ARGS_PATH}")
    if not RECORD_PATH.is_file():
        raise FileNotFoundError(f"Experiment record not found: {RECORD_PATH}")

    args = yaml.safe_load(ARGS_PATH.read_text(encoding="utf-8"))
    original_record_bytes = RECORD_PATH.read_bytes()
    original_record = json.loads(original_record_bytes)

    epochs = int(args["epochs"])
    close_mosaic = int(args.get("close_mosaic", 0))
    mosaic = float(args.get("mosaic", 0.0))
    epoch_index = 0
    shutdown_threshold = epochs - close_mosaic

    # Mirrors the inspected BaseTrainer._do_train control flow.
    mosaic_closed_initially = not bool(close_mosaic)
    shutdown_condition_at_first_epoch = (
        not mosaic_closed_initially and epoch_index >= shutdown_threshold
    )
    closed_before_first_batch = (
        mosaic_closed_initially or shutdown_condition_at_first_epoch
    )

    methods = {
        "BaseTrainer._do_train": BaseTrainer._do_train,
        "BaseTrainer._setup_train": BaseTrainer._setup_train,
        "BaseTrainer._close_dataloader_mosaic": BaseTrainer._close_dataloader_mosaic,
        "DetectionTrainer._close_dataloader_mosaic": (
            DetectionTrainer._close_dataloader_mosaic
        ),
        "YOLODataset.build_transforms": YOLODataset.build_transforms,
        "YOLODataset.close_mosaic": YOLODataset.close_mosaic,
    }

    inspected_sources = {
        name: source_info(method) for name, method in methods.items()
    }

    trainer_source = inspected_sources["BaseTrainer._do_train"]["source"]
    dataset_build_source = inspected_sources["YOLODataset.build_transforms"]["source"]
    dataset_close_source = inspected_sources["YOLODataset.close_mosaic"]["source"]

    # These are configuration/code-path findings, not per-image runtime logs.
    related_augmentations = {}
    for key in ("mosaic", "mixup", "cutmix", "copy_paste"):
        related_augmentations[key] = {
            "configured_value": args.get(key),
            "expected_after_close_mosaic": (
                0.0 if closed_before_first_batch else args.get(key)
            ),
        }

    remaining_configured_augmentations = {
        key: args.get(key)
        for key in (
            "hsv_h",
            "hsv_s",
            "hsv_v",
            "degrees",
            "translate",
            "scale",
            "shear",
            "perspective",
            "flipud",
            "fliplr",
            "bgr",
            "auto_augment",
            "erasing",
        )
        if key in args
    }

    report = {
        "audit_type": "read_only_historical_training_pipeline_source_audit",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(ROOT),
        "python_version": sys.version,
        "platform": platform.platform(),
        "ultralytics_version": ultralytics.__version__,
        "inputs": {
            "args_yaml": str(ARGS_PATH),
            "args_yaml_sha256": sha256_file(ARGS_PATH),
            "original_experiment_record": str(RECORD_PATH),
            "original_experiment_record_sha256": hashlib.sha256(
                original_record_bytes
            ).hexdigest(),
        },
        "epoch_lifecycle": {
            "configured_epochs": epochs,
            "configured_close_mosaic": close_mosaic,
            "configured_mosaic_probability": mosaic,
            "first_epoch_index_zero_based": epoch_index,
            "shutdown_threshold_epoch": shutdown_threshold,
            "mosaic_closed_initially": mosaic_closed_initially,
            "shutdown_condition_at_first_epoch": shutdown_condition_at_first_epoch,
            "expected_closed_before_first_batch": closed_before_first_batch,
            "reason": (
                "The inspected training loop checks the close-mosaic condition "
                "before iterating over the training batches. With the recorded "
                "one-epoch configuration and close_mosaic=10, epoch 0 meets "
                "the shutdown condition."
            ),
        },
        "mosaic_related_augmentations": related_augmentations,
        "other_configured_augmentation_arguments": remaining_configured_augmentations,
        "source_code_indicators": {
            "trainer_loop_contains_shutdown_condition": (
                "epoch >= self.epochs - self.args.close_mosaic"
                in trainer_source
            ),
            "trainer_loop_closes_before_batch_loop": (
                trainer_source.find("self._close_dataloader_mosaic()")
                < trainer_source.find("for i, batch in pbar:")
            ),
            "dataset_build_transforms_source": dataset_build_source,
            "dataset_close_mosaic_source": dataset_close_source,
        },
        "source_inspection": inspected_sources,
        "interpretation": [
            "This audit uses saved arguments and installed source code.",
            "It does not replay the historical training run.",
            "It does not establish the exact random transformations applied "
            "to individual training images.",
            "Augmentation parameters remaining configured are eligible "
            "according to the relevant pipeline, but their per-image "
            "application is not established by this report.",
            "The one-epoch smoke run is not evidence that Mosaic augmentation "
            "was exercised during training.",
            "The checkpoint and original experiment record are not modified."
        ],
    }

    report_path = OUT_DIR / "hrsid_runtime_pipeline_audit.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # Create a separate derivative record; never overwrite the original.
    updated_record = dict(original_record)
    updated_record["training_pipeline_audit"] = {
        "report_path": str(report_path),
        "report_sha256": sha256_file(report_path),
        "original_record_path": str(RECORD_PATH),
        "original_record_sha256": hashlib.sha256(
            original_record_bytes
        ).hexdigest(),
        "ultralytics_version": ultralytics.__version__,
        "configured_epochs": epochs,
        "configured_close_mosaic": close_mosaic,
        "configured_mosaic_probability": mosaic,
        "mosaic_expected_closed_before_first_batch": closed_before_first_batch,
        "interpretation": (
            "Source-level lifecycle inspection indicates that Mosaic and "
            "the close_mosaic-controlled augmentations were disabled before "
            "the first batch of the one-epoch smoke run. Other configured "
            "augmentations may still have been applied. Per-image random "
            "transformations were not logged or reconstructed."
        ),
        "limitations": [
            "This is a source/configuration audit, not a replay of training.",
            "Do not interpret the smoke metrics as a Mosaic-enabled experiment.",
            "Do not infer Sentinel-1 generalisation from this smoke run.",
        ],
    }

    derivative_path = OUT_DIR / "hrsid_smoke_experiment_record_pipeline_audited.json"
    derivative_path.write_text(
        json.dumps(updated_record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print("RUNTIME PIPELINE AUDIT COMPLETE")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"Configured epochs: {epochs}")
    print(f"close_mosaic: {close_mosaic}")
    print(f"mosaic setting in args.yaml: {mosaic}")
    print(f"Shutdown threshold: {shutdown_threshold}")
    print(f"Expected closed before first batch: {closed_before_first_batch}")
    print(f"Original experiment record SHA256: {sha256_file(RECORD_PATH)}")
    print(f"Audit report: {report_path}")
    print(f"Audit report SHA256: {sha256_file(report_path)}")
    print(f"Derivative experiment record: {derivative_path}")
    print(f"Derivative record SHA256: {sha256_file(derivative_path)}")
    print("Original record and checkpoint were not modified.")


if __name__ == "__main__":
    main()
