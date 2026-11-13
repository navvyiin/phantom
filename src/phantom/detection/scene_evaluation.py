"""Auditable axis-aligned detection evaluation against reference annotations.

Prediction centres use (col, row); dimensions use pixels.
Reference boxes use crop-relative pixel-edge xyxy coordinates.
Unmatched predictions are not automatically false positives when annotation
completeness is unknown.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file, reading it in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute IoU for two finite, positive-area xyxy boxes."""
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    if aa.shape != (4,) or bb.shape != (4,):
        raise ValueError("Each box must contain four xyxy coordinates")
    if not np.isfinite(aa).all() or not np.isfinite(bb).all():
        raise ValueError("Box coordinates must be finite")
    if aa[2] <= aa[0] or aa[3] <= aa[1]:
        raise ValueError("First box must have positive area")
    if bb[2] <= bb[0] or bb[3] <= bb[1]:
        raise ValueError("Second box must have positive area")

    ix = max(0.0, min(aa[2], bb[2]) - max(aa[0], bb[0]))
    iy = max(0.0, min(aa[3], bb[3]) - max(aa[1], bb[1]))
    intersection = ix * iy
    union = (
        (aa[2] - aa[0]) * (aa[3] - aa[1])
        + (bb[2] - bb[0]) * (bb[3] - bb[1])
        - intersection
    )
    return float(intersection / union) if union > 0 else 0.0


def prediction_box(prediction: dict[str, Any]) -> list[float]:
    """Convert a saved PHANTOM prediction to pixel-edge xyxy coordinates."""
    col = float(prediction["col"])
    row = float(prediction["row"])
    width = float(prediction["width_px"])
    height = float(prediction["height_px"])
    values = np.asarray([col, row, width, height], dtype=float)
    if not np.isfinite(values).all() or width <= 0 or height <= 0:
        raise ValueError(
            "Prediction centre and dimensions must be finite; dimensions positive"
        )
    return [
        col - width / 2,
        row - height / 2,
        col + width / 2,
        row + height / 2,
    ]


def reference_box(annotation: dict[str, Any]) -> list[float]:
    """Read crop-relative xyxy coordinates from a reference annotation."""
    if "crop_box_xyxy" in annotation:
        box = annotation["crop_box_xyxy"]
    elif all(k in annotation for k in ("left", "top", "right", "bottom")):
        raise ValueError(
            "Scene-coordinate boxes cannot be used for crop predictions; "
            "provide crop_box_xyxy"
        )
    else:
        raise ValueError(
            "Reference needs crop-relative crop_box_xyxy coordinates"
        )

    values = np.asarray(box, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError("Reference box must contain four finite coordinates")
    if values[2] <= values[0] or values[3] <= values[1]:
        raise ValueError("Reference box must have positive area")
    return values.tolist()


def _label(value: Any) -> str:
    if value is True or str(value).strip().lower() == "true":
        return "positive"
    if value is False or str(value).strip().lower() == "false":
        return "negative"
    return "unknown"


def evaluate_scene(
    predictions: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    *,
    scene_id: str,
    iou_thresholds: Sequence[float] = (0.1, 0.5, 0.75),
    searched_area_km2: float | None = None,
    annotation_completeness: str = "unknown",
) -> dict[str, Any]:
    """Greedily match predictions and references one-to-one across all labels."""
    if not scene_id:
        raise ValueError("scene_id is required")
    if annotation_completeness not in {"unknown", "complete"}:
        raise ValueError("annotation_completeness must be unknown or complete")
    if searched_area_km2 is not None and (
        not np.isfinite(searched_area_km2) or searched_area_km2 <= 0
    ):
        raise ValueError("searched_area_km2 must be positive and finite")

    thresholds = sorted(set(float(t) for t in iou_thresholds))
    if not thresholds or any(
        not np.isfinite(t) or not 0 < t <= 1 for t in thresholds
    ):
        raise ValueError("IoU thresholds must be finite values in (0, 1]")

    pred_boxes = [prediction_box(p) for p in predictions]
    ref_boxes = [reference_box(a) for a in annotations]
    labels = [_label(a.get("is_vessel")) for a in annotations]

    pairs = []
    for pi, pb in enumerate(pred_boxes):
        for ri, rb in enumerate(ref_boxes):
            pairs.append((box_iou(pb, rb), pi, ri))
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))

    results: dict[str, Any] = {}
    for threshold in thresholds:
        used_predictions: set[int] = set()
        used_references: set[int] = set()
        matches = []

        for overlap, pi, ri in pairs:
            if overlap < threshold:
                break
            if pi in used_predictions or ri in used_references:
                continue
            used_predictions.add(pi)
            used_references.add(ri)
            annotation = annotations[ri]
            matches.append({
                "prediction_index": pi,
                "prediction_id": predictions[pi].get("detection_id"),
                "raw_detector_score": predictions[pi].get("score_raw"),
                "reference_index": ri,
                "reference_detect_id": annotation.get("detect_id"),
                "reference_source": annotation.get("source"),
                "reference_confidence": annotation.get("confidence"),
                "is_vessel": annotation.get("is_vessel"),
                "label_interpretation": labels[ri],
                "iou": overlap,
            })

        positive_count = labels.count("positive")
        negative_count = labels.count("negative")
        unknown_count = labels.count("unknown")
        positive_matches = sum(
            m["label_interpretation"] == "positive" for m in matches
        )
        negative_matches = sum(
            m["label_interpretation"] == "negative" for m in matches
        )
        unknown_matches = sum(
            m["label_interpretation"] == "unknown" for m in matches
        )
        unmatched_predictions = len(predictions) - len(used_predictions)
        unmatched_positive = positive_count - positive_matches

        # Only complete annotations justify classifying unmatched predictions
        # as false positives. Unknown-label matches make precision uncertain.
        confirmed_fp = (
            unmatched_predictions + negative_matches
            if annotation_completeness == "complete"
            else None
        )
        precision_denominator = (
            positive_matches + negative_matches + unmatched_predictions
        )
        precision = (
            positive_matches / precision_denominator
            if annotation_completeness == "complete"
            and unknown_matches == 0
            and precision_denominator > 0
            else None
        )

        results[str(threshold)] = {
            "prediction_count": len(predictions),
            "reference_count": len(annotations),
            "positive_reference_count": positive_count,
            "negative_reference_count": negative_count,
            "unknown_reference_count": unknown_count,
            "matched_prediction_count": len(matches),
            "positive_matches": positive_matches,
            "negative_label_matches": negative_matches,
            "unknown_label_matches": unknown_matches,
            "unmatched_prediction_count": unmatched_predictions,
            "unmatched_positive_reference_count": unmatched_positive,
            "recall_on_positive_labels": (
                positive_matches / positive_count if positive_count else None
            ),
            "annotation_completeness": annotation_completeness,
            "confirmed_false_positive_count": confirmed_fp,
            "unverified_unmatched_prediction_count": (
                unmatched_predictions if annotation_completeness == "unknown" else 0
            ),
            "precision": precision,
            "searched_area_km2": searched_area_km2,
            "false_alarms_per_100_km2": (
                confirmed_fp * 100.0 / searched_area_km2
                if confirmed_fp is not None and searched_area_km2 is not None
                else None
            ),
            "matches": matches,
        }

    return {
        "schema_version": "1.1",
        "scene_id": scene_id,
        "matching_method": "greedy descending IoU, one-to-one across all label types",
        "box_coordinate_convention": (
            "crop-relative pixel-edge xyxy; prediction centres are col,row"
        ),
        "annotation_completeness": annotation_completeness,
        "results_by_iou_threshold": results,
        "limitations": [
            "Unmatched predictions are not false positives unless annotation completeness is established.",
            "Recall is conditional on the supplied positive annotations.",
            "Greedy matching is deterministic but is not guaranteed to maximize total IoU.",
            "These metrics do not measure dark-vessel probability or maritime intent.",
        ],
    }


def evaluate_saved_files(
    predictions_path: str | Path,
    annotations_path: str | Path,
    output_path: str | Path,
    *,
    scene_id: str | None = None,
    iou_thresholds: Sequence[float] = (0.1, 0.5, 0.75),
    searched_area_km2: float | None = None,
    annotation_completeness: str = "unknown",
) -> dict[str, Any]:
    """Evaluate saved predictions and persist metrics with input provenance."""
    prediction_file = Path(predictions_path)
    annotation_file = Path(annotations_path)
    output = Path(output_path)

    if not prediction_file.is_file():
        raise FileNotFoundError(f"Prediction file not found: {prediction_file}")
    if not annotation_file.is_file():
        raise FileNotFoundError(f"Annotation file not found: {annotation_file}")
    if output.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing evaluation report: {output}"
        )

    prediction_payload = json.loads(
        prediction_file.read_text(encoding="utf-8-sig")
    )
    annotation_payload = json.loads(
        annotation_file.read_text(encoding="utf-8-sig")
    )
    if not isinstance(prediction_payload, dict):
        raise ValueError("Prediction JSON root must be an object")

    predictions = prediction_payload.get("predictions")
    if not isinstance(predictions, list):
        raise ValueError("Prediction JSON must contain a predictions list")

    if isinstance(annotation_payload, list):
        annotations = annotation_payload
    elif isinstance(annotation_payload, dict):
        annotations = annotation_payload.get("annotations_intersecting_crop")
        if annotations is None:
            annotations = annotation_payload.get("annotations")
        if annotations is None:
            annotations = annotation_payload.get("reference_annotations")
        if annotations is None:
            raise ValueError(
                "Annotation JSON must contain annotations_intersecting_crop, "
                "annotations, or reference_annotations"
            )
    else:
        raise ValueError("Unsupported annotation JSON structure")

    if not isinstance(annotations, list):
        raise ValueError("Annotations must be a list")

    annotation_scene_id = (
        annotation_payload.get("scene_id", "")
        if isinstance(annotation_payload, dict)
        else ""
    )
    manifest = prediction_payload.get("manifest") or {}
    if not isinstance(manifest, dict):
        manifest = {}

    resolved_scene_id = (
        scene_id
        or annotation_scene_id
        or manifest.get("scene_id", "")
    )
    if not resolved_scene_id and predictions:
        resolved_scene_id = predictions[0].get("scene_id")
    if not resolved_scene_id:
        raise ValueError("Pass scene_id explicitly; it could not be inferred")

    thresholds = sorted(set(float(t) for t in iou_thresholds))
    report = evaluate_scene(
        predictions,
        annotations,
        scene_id=resolved_scene_id,
        iou_thresholds=thresholds,
        searched_area_km2=searched_area_km2,
        annotation_completeness=annotation_completeness,
    )

    source_file = Path(__file__).resolve()
    report["evaluation_config"] = {
        "iou_thresholds": thresholds,
        "searched_area_km2": searched_area_km2,
        "annotation_completeness": annotation_completeness,
        "matching_method": report["matching_method"],
        "box_coordinate_convention": report["box_coordinate_convention"],
    }
    report["inputs"] = {
        "predictions_path_supplied": str(prediction_file),
        "predictions_path_absolute": str(prediction_file.resolve()),
        "predictions_sha256": _sha256_file(prediction_file),
        "annotations_path_supplied": str(annotation_file),
        "annotations_path_absolute": str(annotation_file.resolve()),
        "annotations_sha256": _sha256_file(annotation_file),
        "prediction_manifest": manifest,
        "annotation_coordinate_convention": (
            annotation_payload.get("coordinate_convention")
            if isinstance(annotation_payload, dict)
            else None
        ),
    }
    report["provenance"] = {
        "evaluator_source_path": str(source_file),
        "evaluator_source_sha256": _sha256_file(source_file),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "ultralytics_version": _package_version("ultralytics"),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    try:
        temporary.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8",
        )
        # Recheck immediately before publication to avoid ordinary overwrites.
        if output.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing evaluation report: {output}"
            )
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()

    return report
