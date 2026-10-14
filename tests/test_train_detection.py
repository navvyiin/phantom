from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from phantom.detection.train_detection import (
    train_yolo_detection,
    validate_yolo_detection_dataset,
)


def make_dataset(tmp_path: Path, *, authorized: bool = True) -> Path:
    root = tmp_path / "dataset"
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True)
    yaml_path = root / "data.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "path": str(root),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": {0: "ship"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (root / "dataset_manifest.json").write_text(
        json.dumps(
            {
                "task": "axis_aligned_object_detection",
                "acceptance": {"training_authorized": authorized},
            }
        ),
        encoding="utf-8",
    )
    return yaml_path


def test_validate_dataset_resolves_splits_and_class(tmp_path: Path) -> None:
    yaml_path = make_dataset(tmp_path)
    resolved = validate_yolo_detection_dataset(yaml_path)
    assert resolved["nc"] == 1
    assert resolved["names"] == {0: "ship"}
    assert Path(resolved["train"]).is_dir()
    assert Path(resolved["val"]).is_dir()
    assert Path(resolved["test"]).is_dir()
    assert len(resolved["yaml_sha256"]) == 64


def test_validate_dataset_rejects_missing_train_path(tmp_path: Path) -> None:
    yaml_path = make_dataset(tmp_path)
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    data["train"] = "images/not_there"
    yaml_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        validate_yolo_detection_dataset(yaml_path)


def test_validate_dataset_requires_contiguous_class_ids(tmp_path: Path) -> None:
    yaml_path = make_dataset(tmp_path)
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    data["names"] = {1: "ship"}
    yaml_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="contiguous"):
        validate_yolo_detection_dataset(yaml_path)


def test_provisional_manifest_blocks_training_by_default(tmp_path: Path) -> None:
    yaml_path = make_dataset(tmp_path, authorized=False)
    with pytest.raises(PermissionError, match="does not authorize"):
        train_yolo_detection(yaml_path, epochs=1)


def test_invalid_training_parameters_fail_before_model_load(tmp_path: Path) -> None:
    yaml_path = make_dataset(tmp_path)
    with pytest.raises(ValueError, match="epochs"):
        train_yolo_detection(yaml_path, epochs=0)


def test_authorized_manifest_allows_entry_to_training_imports(tmp_path: Path) -> None:
    # This tests validation/authorization only; do not start a model run.
    yaml_path = make_dataset(tmp_path, authorized=True)
    resolved = validate_yolo_detection_dataset(yaml_path)
    assert resolved["nc"] == 1


def test_missing_manifest_blocks_training_by_default(tmp_path: Path) -> None:
    yaml_path = make_dataset(tmp_path)
    (yaml_path.parent / "dataset_manifest.json").unlink()

    with pytest.raises(PermissionError, match="manifest is missing"):
        train_yolo_detection(yaml_path, epochs=1)


def test_manifest_with_wrong_task_is_rejected(tmp_path: Path) -> None:
    yaml_path = make_dataset(tmp_path)
    manifest_path = yaml_path.parent / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["task"] = "oriented_object_detection"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="not for axis-aligned detection"):
        train_yolo_detection(yaml_path, epochs=1)


def test_malformed_manifest_acceptance_is_rejected(tmp_path: Path) -> None:
    yaml_path = make_dataset(tmp_path)
    manifest_path = yaml_path.parent / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["acceptance"] = []
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="acceptance"):
        train_yolo_detection(yaml_path, epochs=1)


def _prepare_authorized_lifecycle_dataset(tmp_path: Path) -> Path:
    yaml_path = make_dataset(tmp_path)
    manifest_path = yaml_path.parent / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["task"] = "axis_aligned_object_detection"
    acceptance = manifest.setdefault("acceptance", {})
    acceptance["training_authorized"] = True
    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    return yaml_path


def _install_fake_training_modules(monkeypatch, fake_yolo) -> None:
    import sys
    from types import SimpleNamespace

    fake_torch = SimpleNamespace(
        manual_seed=lambda seed: None,
        cuda=SimpleNamespace(
            is_available=lambda: False,
            manual_seed_all=lambda seed: None,
        ),
    )
    fake_ultralytics = SimpleNamespace(YOLO=fake_yolo)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)


def test_training_config_is_written_before_model_loading(
    tmp_path: Path, monkeypatch
) -> None:
    yaml_path = _prepare_authorized_lifecycle_dataset(tmp_path)
    run_dir = tmp_path / "runs" / "status-test"
    config_path = run_dir / "phantom_detection_train_config.json"

    class FakeModel:
        def train(self, **kwargs):
            config = json.loads(config_path.read_text(encoding="utf-8"))
            assert config["status"] == "training"
            return {"fake": "results"}

    def fake_yolo(model_name):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        assert config["status"] == "initialised"
        assert config["model_name"] == model_name
        return FakeModel()

    _install_fake_training_modules(monkeypatch, fake_yolo)

    result = train_yolo_detection(
        yaml_path,
        model_name="fake-model.pt",
        epochs=1,
        project=str(run_dir.parent),
        name=run_dir.name,
    )

    assert result == {"fake": "results"}
    final_config = json.loads(config_path.read_text(encoding="utf-8"))
    assert final_config["status"] == "completed"


def test_training_failure_is_recorded(
    tmp_path: Path, monkeypatch
) -> None:
    yaml_path = _prepare_authorized_lifecycle_dataset(tmp_path)
    run_dir = tmp_path / "runs" / "failed-test"
    config_path = run_dir / "phantom_detection_train_config.json"

    class FakeModel:
        def train(self, **kwargs):
            raise RuntimeError("deliberate test failure")

    _install_fake_training_modules(monkeypatch, lambda model_name: FakeModel())

    with pytest.raises(RuntimeError, match="deliberate test failure"):
        train_yolo_detection(
            yaml_path,
            model_name="fake-model.pt",
            epochs=1,
            project=str(run_dir.parent),
            name=run_dir.name,
        )

    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["status"] == "failed"
    assert config["error_type"] == "RuntimeError"
    assert "deliberate test failure" in config["error_message"]


def test_successful_training_records_completed_status(
    tmp_path: Path, monkeypatch
) -> None:
    yaml_path = _prepare_authorized_lifecycle_dataset(tmp_path)
    run_dir = tmp_path / "runs" / "completed-test"
    config_path = run_dir / "phantom_detection_train_config.json"

    class FakeModel:
        def train(self, **kwargs):
            return {"fake": "results"}

    _install_fake_training_modules(monkeypatch, lambda model_name: FakeModel())

    result = train_yolo_detection(
        yaml_path,
        model_name="fake-model.pt",
        epochs=1,
        project=str(run_dir.parent),
        name=run_dir.name,
    )

    assert result == {"fake": "results"}
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["status"] == "completed"
    assert "error_type" not in config
