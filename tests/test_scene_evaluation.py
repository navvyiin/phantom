import numpy as np
import pytest

from phantom.detection.scene_evaluation import (
    box_iou,
    evaluate_scene,
    prediction_box,
)


def prediction(detection_id, col, row, width, height, score=0.8):
    return {
        "detection_id": detection_id,
        "col": col,
        "row": row,
        "width_px": width,
        "height_px": height,
        "score_raw": score,
    }


def annotation(detect_id, box, is_vessel):
    return {
        "detect_id": detect_id,
        "crop_box_xyxy": box,
        "is_vessel": is_vessel,
        "source": "manual",
        "confidence": "HIGH",
    }


def test_box_iou_identical_boxes_is_one():
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)


def test_box_iou_disjoint_boxes_is_zero():
    assert box_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0


def test_prediction_box_uses_col_row_and_pixel_edges():
    box = prediction_box(prediction("p1", col=20, row=30, width=8, height=4))
    assert box == [16, 28, 24, 32]


def test_matching_is_one_to_one_across_positive_and_negative_labels():
    predictions = [
        prediction("p1", 5, 5, 10, 10),
        prediction("p2", 5, 5, 10, 10),
    ]
    annotations = [
        annotation("positive", [0, 0, 10, 10], True),
        annotation("negative", [0, 0, 10, 10], False),
    ]

    report = evaluate_scene(
        predictions,
        annotations,
        scene_id="test-scene",
        iou_thresholds=(0.5,),
    )
    result = report["results_by_iou_threshold"]["0.5"]

    assert result["matched_prediction_count"] == 2
    assert result["positive_matches"] == 1
    assert result["negative_label_matches"] == 1
    assert result["unmatched_prediction_count"] == 0


def test_incomplete_annotations_do_not_turn_unmatched_predictions_into_false_positives():
    predictions = [prediction("p1", 50, 50, 10, 10)]
    annotations = [annotation("a1", [0, 0, 10, 10], True)]

    report = evaluate_scene(
        predictions,
        annotations,
        scene_id="test-scene",
        iou_thresholds=(0.5,),
        annotation_completeness="unknown",
    )
    result = report["results_by_iou_threshold"]["0.5"]

    assert result["unmatched_prediction_count"] == 1
    assert result["confirmed_false_positive_count"] is None
    assert result["unverified_unmatched_prediction_count"] == 1
    assert result["precision"] is None
    assert result["false_alarms_per_100_km2"] is None


def test_complete_annotations_allow_false_positive_count():
    predictions = [prediction("p1", 50, 50, 10, 10)]
    annotations = [annotation("a1", [0, 0, 10, 10], True)]

    report = evaluate_scene(
        predictions,
        annotations,
        scene_id="test-scene",
        iou_thresholds=(0.5,),
        annotation_completeness="complete",
        searched_area_km2=2.0,
    )
    result = report["results_by_iou_threshold"]["0.5"]

    assert result["confirmed_false_positive_count"] == 1
    assert result["precision"] == 0.0
    assert result["false_alarms_per_100_km2"] == 50.0


@pytest.mark.parametrize("box", [
    [0, 0, 0, 10],
    [0, 0, 10, 0],
    [0, 0, float("nan"), 10],
])
def test_invalid_boxes_are_rejected(box):
    with pytest.raises(ValueError):
        box_iou(box, [0, 0, 10, 10])


def test_invalid_iou_threshold_is_rejected():
    with pytest.raises(ValueError):
        evaluate_scene(
            [],
            [],
            scene_id="test-scene",
            iou_thresholds=(0.0,),
        )

def test_negative_label_match_is_not_counted_as_true_positive():
    predictions = [prediction("p1", 5, 5, 10, 10)]
    annotations = [annotation("a1", [0, 0, 10, 10], False)]

    report = evaluate_scene(
        predictions,
        annotations,
        scene_id="test-scene",
        iou_thresholds=(0.5,),
        annotation_completeness="complete",
    )
    result = report["results_by_iou_threshold"]["0.5"]

    assert result["positive_matches"] == 0
    assert result["negative_label_matches"] == 1
    assert result["confirmed_false_positive_count"] == 1
    assert result["precision"] == 0.0


def test_saved_report_records_input_and_evaluator_hashes(tmp_path):
    import hashlib
    import json

    from phantom.detection.scene_evaluation import evaluate_saved_files

    predictions_path = tmp_path / "predictions.json"
    annotations_path = tmp_path / "annotations.json"
    output_path = tmp_path / "report.json"

    predictions_path.write_text(
        json.dumps({
            "manifest": {"scene_id": "test-scene"},
            "predictions": [prediction("p1", 5, 5, 10, 10)],
        }),
        encoding="utf-8",
    )
    annotations_path.write_text(
        json.dumps({
            "scene_id": "test-scene",
            "annotations_intersecting_crop": [
                annotation("a1", [0, 0, 10, 10], True)
            ],
            "coordinate_convention": "crop-relative pixel-edge xyxy",
        }),
        encoding="utf-8",
    )

    report = evaluate_saved_files(
        predictions_path,
        annotations_path,
        output_path,
        iou_thresholds=(0.5,),
        annotation_completeness="unknown",
    )

    expected_prediction_hash = hashlib.sha256(
        predictions_path.read_bytes()
    ).hexdigest()
    expected_annotation_hash = hashlib.sha256(
        annotations_path.read_bytes()
    ).hexdigest()

    assert report["inputs"]["predictions_sha256"] == expected_prediction_hash
    assert report["inputs"]["annotations_sha256"] == expected_annotation_hash
    assert len(report["provenance"]["evaluator_source_sha256"]) == 64
    assert report["provenance"]["numpy_version"] == np.__version__
    assert report["evaluation_config"]["iou_thresholds"] == [0.5]
    assert output_path.is_file()

    saved_report = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved_report["inputs"]["predictions_sha256"] == expected_prediction_hash


def test_saved_report_refuses_to_overwrite_existing_output(tmp_path):
    import json

    from phantom.detection.scene_evaluation import evaluate_saved_files

    predictions_path = tmp_path / "predictions.json"
    annotations_path = tmp_path / "annotations.json"
    output_path = tmp_path / "report.json"

    predictions_path.write_text(
        json.dumps({"predictions": []}), encoding="utf-8"
    )
    annotations_path.write_text(
        json.dumps({
            "scene_id": "test-scene",
            "annotations": [],
        }),
        encoding="utf-8",
    )
    output_path.write_text("preserve me", encoding="utf-8")

    with pytest.raises(FileExistsError):
        evaluate_saved_files(
            predictions_path,
            annotations_path,
            output_path,
            scene_id="test-scene",
        )

    assert output_path.read_text(encoding="utf-8") == "preserve me"
