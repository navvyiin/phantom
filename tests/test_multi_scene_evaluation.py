import json
from pathlib import Path

import pytest

from phantom.detection.multi_scene_evaluation import run_multi_scene_evaluation


def write_scene_inputs(root: Path, scene_id: str, prediction_col: float):
    pred_path = root / f"{scene_id}_predictions.json"
    ann_path = root / f"{scene_id}_annotations.json"

    pred_path.write_text(json.dumps({
        "manifest": {"scene_id": scene_id},
        "predictions": [{
            "detection_id": f"{scene_id}-p1",
            "scene_id": scene_id,
            "col": prediction_col,
            "row": 5,
            "width_px": 10,
            "height_px": 10,
            "score_raw": 0.8
        }]
    }), encoding="utf-8")

    ann_path.write_text(json.dumps({
        "scene_id": scene_id,
        "coordinate_convention": "crop-relative pixel-edge xyxy",
        "annotations_intersecting_crop": [{
            "detect_id": f"{scene_id}-a1",
            "crop_box_xyxy": [0, 0, 10, 10],
            "is_vessel": True,
            "source": "manual",
            "confidence": "HIGH"
        }]
    }), encoding="utf-8")

    return pred_path.name, ann_path.name


def write_manifest(root: Path, scenes: list[dict]) -> Path:
    path = root / "evaluation_manifest.json"
    path.write_text(json.dumps({
        "schema_version": "1.0",
        "independence_unit": "scene",
        "iou_thresholds": [0.5],
        "bootstrap": {
            "confidence": 0.95,
            "n_bootstrap": 500,
            "seed": 2026
        },
        "scenes": scenes
    }), encoding="utf-8")
    return path


def test_multi_scene_runner_writes_reports_and_summary(tmp_path):
    p1, a1 = write_scene_inputs(tmp_path, "scene-A", 5)
    p2, a2 = write_scene_inputs(tmp_path, "scene-B", 50)
    manifest = write_manifest(tmp_path, [
        {"scene_id": "scene-A", "predictions_path": p1,
         "annotations_path": a1},
        {"scene_id": "scene-B", "predictions_path": p2,
         "annotations_path": a2}
    ])

    output = tmp_path / "results"
    summary = run_multi_scene_evaluation(manifest, output)

    assert summary["n_scenes"] == 2
    assert len(summary["manifest_sha256"]) == 64
    assert (output / "multi_scene_summary.json").is_file()
    assert len(list((output / "per_scene").glob("*.json"))) == 2

    recall = summary["metrics_by_iou_threshold"]["0.5"][
        "recall_on_positive_labels"
    ]
    assert recall["n_scenes"] == 2
    assert recall["mean"] == pytest.approx(0.5)
    assert recall["lower"] is not None
    assert recall["upper"] is not None


def test_multi_scene_runner_rejects_duplicate_scene_ids(tmp_path):
    p1, a1 = write_scene_inputs(tmp_path, "scene-A", 5)
    p2, a2 = write_scene_inputs(tmp_path, "scene-B", 50)
    manifest = write_manifest(tmp_path, [
        {"scene_id": "duplicate", "predictions_path": p1,
         "annotations_path": a1},
        {"scene_id": "duplicate", "predictions_path": p2,
         "annotations_path": a2}
    ])

    with pytest.raises(ValueError, match="Duplicate scene IDs"):
        run_multi_scene_evaluation(manifest, tmp_path / "results")

    assert not (tmp_path / "results").exists()


def test_multi_scene_runner_refuses_to_overwrite_summary(tmp_path):
    p1, a1 = write_scene_inputs(tmp_path, "scene-A", 5)
    p2, a2 = write_scene_inputs(tmp_path, "scene-B", 50)
    manifest = write_manifest(tmp_path, [
        {"scene_id": "scene-A", "predictions_path": p1,
         "annotations_path": a1},
        {"scene_id": "scene-B", "predictions_path": p2,
         "annotations_path": a2}
    ])

    output = tmp_path / "results"
    output.mkdir()
    existing = output / "multi_scene_summary.json"
    existing.write_text("preserve me", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_multi_scene_evaluation(manifest, output)

    assert existing.read_text(encoding="utf-8") == "preserve me"


def test_multi_scene_runner_requires_scene_level_independence(tmp_path):
    manifest = write_manifest(tmp_path, [
        {"scene_id": "scene-A", "predictions_path": "a.json",
         "annotations_path": "aa.json"},
        {"scene_id": "scene-B", "predictions_path": "b.json",
         "annotations_path": "bb.json"}
    ])
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["independence_unit"] = "tile"
    manifest.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="independence_unit"):
        run_multi_scene_evaluation(manifest, tmp_path / "results")
