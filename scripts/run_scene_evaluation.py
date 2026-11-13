from pathlib import Path

from phantom.detection.scene_evaluation import evaluate_saved_files

predictions = Path(
    "artifacts/validation/xview3_vv_labelled_crop_inference_20261015/predictions.json"
)
annotations = Path(
    "artifacts/validation/xview3_vv_labelled_crop_20261015/reference_annotations.json"
)
output = Path(
    "artifacts/validation/xview3_vv_labelled_crop_inference_20261015/"
    "scene_evaluation_v3.json"
)

report = evaluate_saved_files(
    predictions,
    annotations,
    output,
    scene_id="b1844cde847a3942v_labelled_crop",
    iou_thresholds=(0.1, 0.5, 0.75),
    annotation_completeness="unknown",
)

print(f"Report: {output}")
print(f"Prediction SHA256: {report['inputs']['predictions_sha256']}")
print(f"Annotation SHA256: {report['inputs']['annotations_sha256']}")
print(f"Evaluator SHA256: {report['provenance']['evaluator_source_sha256']}")
print(f"Generated UTC: {report['provenance']['generated_at_utc']}")

for threshold, result in report["results_by_iou_threshold"].items():
    print(
        f"IoU={threshold}: "
        f"positive_matches={result['positive_matches']}, "
        f"negative_label_matches={result['negative_label_matches']}, "
        f"unmatched_predictions={result['unmatched_prediction_count']}, "
        f"positive_recall={result['recall_on_positive_labels']}, "
        f"precision={result['precision']}"
    )
