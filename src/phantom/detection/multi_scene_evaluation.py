"""Multi-scene evaluation with scene-level uncertainty estimates."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from phantom.detection.scene_evaluation import evaluate_saved_files


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bootstrap_mean(
    values: list[float],
    *,
    confidence: float,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Percentile bootstrap over independent scene-level metric values."""
    data = np.asarray(values, dtype=float)
    data = data[np.isfinite(data)]

    result: dict[str, Any] = {
        "n_scenes": int(data.size),
        "mean": float(data.mean()) if data.size else None,
        "confidence": confidence,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "lower": None,
        "upper": None,
        "interval_status": "insufficient_independent_scenes",
    }

    if data.size < 2:
        return result

    rng = np.random.default_rng(seed)
    samples = rng.choice(
        data,
        size=(n_bootstrap, data.size),
        replace=True,
    ).mean(axis=1)
    alpha = (1.0 - confidence) / 2.0

    result.update({
        "lower": float(np.quantile(samples, alpha)),
        "upper": float(np.quantile(samples, 1.0 - alpha)),
        "interval_status": "computed_scene_level_percentile_bootstrap",
    })
    return result


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return cleaned[:80] or "scene"


def run_multi_scene_evaluation(
    manifest_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Evaluate one prediction/annotation pair per independent scene.

    Input manifest paths are resolved relative to the manifest's directory.
    Existing output files are never overwritten.
    """
    manifest_file = Path(manifest_path).resolve()
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Evaluation manifest not found: {manifest_file}")

    raw_manifest = manifest_file.read_bytes()
    manifest = json.loads(raw_manifest.decode("utf-8-sig"))
    if not isinstance(manifest, dict):
        raise ValueError("Manifest root must be a JSON object")
    if manifest.get("schema_version") != "1.0":
        raise ValueError("Manifest schema_version must be '1.0'")
    if manifest.get("independence_unit") != "scene":
        raise ValueError(
            "independence_unit must be 'scene'; crops are not independent scenes"
        )

    entries = manifest.get("scenes")
    if not isinstance(entries, list) or len(entries) < 2:
        raise ValueError("Manifest must contain at least two scene entries")

    scene_ids: list[str] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Scene entry {index} must be an object")
        scene_id = entry.get("scene_id")
        if not isinstance(scene_id, str) or not scene_id.strip():
            raise ValueError(f"Scene entry {index} requires a non-empty scene_id")
        scene_ids.append(scene_id)

        for key in ("predictions_path", "annotations_path"):
            value = entry.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Scene {scene_id!r} requires {key}"
                )

    if len(set(scene_ids)) != len(scene_ids):
        duplicates = sorted({sid for sid in scene_ids if scene_ids.count(sid) > 1})
        raise ValueError(
            "Duplicate scene IDs are not allowed in scene-level bootstrap: "
            + ", ".join(duplicates)
        )

    thresholds = manifest.get("iou_thresholds", [0.1, 0.5, 0.75])
    if not isinstance(thresholds, list) or not thresholds:
        raise ValueError("iou_thresholds must be a non-empty JSON list")
    thresholds = sorted(set(float(value) for value in thresholds))
    if any(not np.isfinite(value) or not 0 < value <= 1 for value in thresholds):
        raise ValueError("IoU thresholds must be finite values in (0, 1]")

    bootstrap = manifest.get("bootstrap", {})
    if not isinstance(bootstrap, dict):
        raise ValueError("bootstrap must be an object")
    confidence = float(bootstrap.get("confidence", 0.95))
    n_bootstrap = int(bootstrap.get("n_bootstrap", 5000))
    seed = int(bootstrap.get("seed", 2026))
    if not 0 < confidence < 1:
        raise ValueError("bootstrap.confidence must be between 0 and 1")
    if n_bootstrap < 100:
        raise ValueError("bootstrap.n_bootstrap must be at least 100")
    if seed < 0:
        raise ValueError("bootstrap.seed must be non-negative")

    root = manifest_file.parent
    destination = Path(output_dir).resolve()
    per_scene_dir = destination / "per_scene"
    summary_path = destination / "multi_scene_summary.json"

    planned_reports = [
        per_scene_dir / f"{index:03d}_{_slug(entry['scene_id'])}.json"
        for index, entry in enumerate(entries, start=1)
    ]
    planned_outputs = [summary_path, *planned_reports]
    existing_outputs = [path for path in planned_outputs if path.exists()]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite existing outputs: "
            + "; ".join(str(path) for path in existing_outputs)
        )

    # Resolve and validate every input before generating any output.
    resolved_entries = []
    for entry in entries:
        prediction_path = (root / entry["predictions_path"]).resolve()
        annotation_path = (root / entry["annotations_path"]).resolve()
        if not prediction_path.is_file():
            raise FileNotFoundError(
                f"Predictions for {entry['scene_id']}: {prediction_path}"
            )
        if not annotation_path.is_file():
            raise FileNotFoundError(
                f"Annotations for {entry['scene_id']}: {annotation_path}"
            )
        resolved_entries.append((entry, prediction_path, annotation_path))

    per_scene_dir.mkdir(parents=True, exist_ok=True)
    scene_records: list[dict[str, Any]] = []

    for index, (entry, prediction_path, annotation_path) in enumerate(
        resolved_entries, start=1
    ):
        report_path = planned_reports[index - 1]
        report = evaluate_saved_files(
            prediction_path,
            annotation_path,
            report_path,
            scene_id=entry["scene_id"],
            iou_thresholds=thresholds,
            searched_area_km2=entry.get("searched_area_km2"),
            annotation_completeness=entry.get(
                "annotation_completeness", "unknown"
            ),
        )

        scene_records.append({
            "scene_id": entry["scene_id"],
            "report_path": str(report_path),
            "report_sha256": _sha256_file(report_path),
            "predictions_sha256": report["inputs"]["predictions_sha256"],
            "annotations_sha256": report["inputs"]["annotations_sha256"],
            "results_by_iou_threshold": report["results_by_iou_threshold"],
        })

    summary_metrics: dict[str, Any] = {}
    metric_fields = (
        "recall_on_positive_labels",
        "precision",
        "false_alarms_per_100_km2",
    )

    for threshold in thresholds:
        threshold_key = str(threshold)
        summary_metrics[threshold_key] = {}
        for metric_index, metric_name in enumerate(metric_fields):
            values = []
            for record in scene_records:
                value = record["results_by_iou_threshold"][threshold_key].get(
                    metric_name
                )
                if value is not None and np.isfinite(float(value)):
                    values.append(float(value))

            summary_metrics[threshold_key][metric_name] = _bootstrap_mean(
                values,
                confidence=confidence,
                n_bootstrap=n_bootstrap,
                seed=seed + metric_index,
            )

    summary = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "independence_unit": "scene",
        "n_scenes": len(scene_records),
        "manifest_path": str(manifest_file),
        "manifest_sha256": _sha256_file(manifest_file),
        "evaluation_config": {
            "iou_thresholds": thresholds,
            "bootstrap_confidence": confidence,
            "bootstrap_replicates": n_bootstrap,
            "bootstrap_seed": seed,
            "annotation_completeness_by_scene": {
                entry["scene_id"]: entry.get(
                    "annotation_completeness", "unknown"
                )
                for entry in entries
            },
        },
        "metrics_by_iou_threshold": summary_metrics,
        "scenes": scene_records,
        "limitations": [
            "Bootstrap resampling uses one metric value per distinct scene.",
            "At least two scenes with a finite value are required for an interval.",
            "Averaged scene-level metrics are not pooled detection-level metrics.",
            "Precision and false-alarm rates remain unavailable when annotation completeness or searched area is unknown.",
            "The runner rejects duplicate scene IDs but cannot establish independence of different scene IDs by itself.",
        ],
    }

    # Publish the combined summary last, after all per-scene reports are complete.
    temporary = summary_path.with_suffix(".json.tmp")
    try:
        temporary.write_text(
            json.dumps(summary, indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8",
        )
        if summary_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing summary: {summary_path}"
            )
        temporary.replace(summary_path)
    finally:
        if temporary.exists():
            temporary.unlink()

    return summary
