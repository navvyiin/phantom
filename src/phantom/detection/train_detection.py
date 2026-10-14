
"""Axis-aligned Ultralytics detection training for PHANTOM.

This module is deliberately separate from train_yolo_obb. HRSID COCO boxes
are converted to horizontal YOLO boxes; they do not contain trustworthy
oriented-box angles.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_yolo_detection_dataset(data_yaml: str | Path) -> dict[str, Any]:
    """Validate a standard Ultralytics detection YAML and resolve split paths.

    This validates dataset structure and class metadata. It does not establish
    source-scene independence or authorize scientific generalization claims.
    """
    yaml_path = Path(data_yaml).resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(yaml_path)

    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Dataset validation requires PyYAML") from exc

    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Dataset YAML must contain a mapping")

    names = raw.get("names")
    if isinstance(names, list):
        normalized_names = {index: name for index, name in enumerate(names)}
    elif isinstance(names, dict):
        try:
            normalized_names = {int(key): value for key, value in names.items()}
        except (TypeError, ValueError) as exc:
            raise ValueError("Class IDs must be integers") from exc
    else:
        raise ValueError("Dataset YAML must define names as a list or mapping")

    if not normalized_names:
        raise ValueError("Dataset YAML must define at least one class")
    if any(
        not isinstance(name, str) or not name.strip()
        for name in normalized_names.values()
    ):
        raise ValueError("Every class name must be a non-empty string")
    if sorted(normalized_names) != list(range(len(normalized_names))):
        raise ValueError("Class IDs must be contiguous and start at zero")

    dataset_root_value = raw.get("path", yaml_path.parent)
    dataset_root = Path(dataset_root_value)
    if not dataset_root.is_absolute():
        dataset_root = (yaml_path.parent / dataset_root).resolve()

    resolved: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        value = raw.get(split)
        if value is None:
            if split in {"train", "val"}:
                raise ValueError(f"Dataset YAML must define '{split}'")
            continue

        if isinstance(value, str):
            values = [value]
        elif isinstance(value, list) and all(
            isinstance(item, str) for item in value
        ):
            values = value
        else:
            raise ValueError(
                f"Dataset YAML '{split}' must be a path or list of paths"
            )

        paths = []
        for item in values:
            path = Path(item)
            if not path.is_absolute():
                path = dataset_root / path
            path = path.resolve()
            if not path.exists():
                raise FileNotFoundError(
                    f"{split} path does not exist: {path}"
                )
            paths.append(str(path))

        resolved[split] = paths[0] if len(paths) == 1 else paths

    class_count = len(normalized_names)
    if "nc" in raw and int(raw["nc"]) != class_count:
        raise ValueError(
            f"nc={raw['nc']} disagrees with {class_count} class names"
        )

    return {
        "yaml_path": str(yaml_path),
        "yaml_sha256": _sha256_file(yaml_path),
        "path": str(dataset_root),
        "train": resolved["train"],
        "val": resolved["val"],
        "test": resolved.get("test"),
        "nc": class_count,
        "names": normalized_names,
    }


def train_yolo_detection(
    data_yaml: str | Path,
    *,
    model_name: str = "yolo11s.pt",
    epochs: int = 100,
    imgsz: int = 800,
    batch: int = 8,
    seed: int = 2026,
    device: str | int = "cpu",
    project: str = "runs/phantom-detection",
    name: str = "hrsid-aabb-baseline",
    allow_provisional_split: bool = False,
    **kwargs: Any,
) -> Any:
    """Train a horizontal-box YOLO detector.

    Training requires an authorized dataset manifest unless
    allow_provisional_split=True is explicitly supplied for exploratory work.
    Provisional results must not be reported as independent-scene
    generalization evidence.
    """
    if epochs < 1 or imgsz < 32 or batch < 1:
        raise ValueError("epochs, batch and image size are invalid")
    if not name or Path(name).name != name:
        raise ValueError("name must be a non-empty run-directory name")

    dataset = validate_yolo_detection_dataset(data_yaml)
    manifest_path = Path(dataset["path"]) / "dataset_manifest.json"

    if not manifest_path.is_file():
        if not allow_provisional_split:
            raise PermissionError(
                "Dataset manifest is missing. Training requires a valid manifest "
                "or explicit allow_provisional_split=True for exploratory work."
            )
        manifest = None
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("Dataset manifest must contain a JSON object")

        if manifest.get("task") != "axis_aligned_object_detection":
            raise ValueError(
                "Dataset manifest is not for axis-aligned detection"
            )

        acceptance = manifest.get("acceptance", {})
        if not isinstance(acceptance, dict):
            raise ValueError(
                "Dataset manifest acceptance must be a JSON object"
            )

        if (
            not acceptance.get("training_authorized", False)
            and not allow_provisional_split
        ):
            raise PermissionError(
                "Dataset manifest does not authorize training. Resolve source-scene "
                "provenance first, or set allow_provisional_split=True for an explicitly "
                "exploratory run whose metrics are not independent-scene evidence."
            )

    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Training requires the ml extra and a compatible PyTorch installation"
        ) from exc

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


    run_dir = Path(project) / name
    run_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "status": "initialised",
        "task": "axis_aligned_object_detection",
        "data_yaml": dataset["yaml_path"],
        "data_yaml_sha256": dataset["yaml_sha256"],
        "dataset_manifest": str(manifest_path) if manifest_path.is_file() else None,
        "dataset_manifest_sha256": (
            _sha256_file(manifest_path) if manifest_path.is_file() else None
        ),
        "model_name": model_name,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "seed": seed,
        "device": str(device),
        "allow_provisional_split": allow_provisional_split,
        "training_authorized_in_manifest": (
            manifest.get("acceptance", {}).get("training_authorized", False)
            if manifest is not None
            else False
        ),
        "source_scene_independence_verified": False,
        "metrics_interpretation": (
            "Exploratory only; source-scene independence has not been verified."
            if allow_provisional_split
            else "Training proceeded only after dataset manifest authorization."
        ),
        "kwargs": kwargs,
    }
    config_path = run_dir / "phantom_detection_train_config.json"

    def write_config() -> None:
        config_path.write_text(
            json.dumps(config, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    write_config()

    try:
        model = YOLO(model_name)
        config["status"] = "training"
        write_config()

        results = model.train(
            data=dataset["yaml_path"],
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            seed=seed,
            device=device,
            project=project,
            name=name,
            **kwargs,
        )
    except Exception as exc:
        config["status"] = "failed"
        config["error_type"] = type(exc).__name__
        config["error_message"] = str(exc)
        write_config()
        raise

    config["status"] = "completed"
    write_config()
    return results
