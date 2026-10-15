"""Full-scene inference contracts and provenance-preserving prediction outputs."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class TileContext:
    """Spatial and scene provenance needed to interpret tile-local predictions."""

    scene_id: str
    tile_id: str
    row_off: int
    col_off: int
    height: int
    width: int
    source_width: int
    source_height: int
    transform: object
    crs: object
    source_path: str


@dataclass(frozen=True)
class DetectionCandidate:
    """Detector output in tile-local pixel coordinates.

    Coordinates identify the centre of a candidate. ``score_raw`` is a detector
    score, not necessarily a calibrated probability. Box dimensions are in pixels.
    """

    x_center: float
    y_center: float
    width: float
    height: float
    score_raw: float
    class_name: str = "vessel"
    orientation_rad: float | None = None
    attributes: dict[str, object] | None = None


class TileDetector(Protocol):
    """Adapter contract for learned or classical tile-level detectors."""

    model_version: str

    def predict(
        self,
        image: np.ma.MaskedArray,
        *,
        band: str,
        tile: TileContext,
    ) -> Sequence[DetectionCandidate]:
        """Return tile-local candidates; do not return scene-global coordinates."""
        ...


@dataclass(frozen=True)
class ScenePrediction:
    """One georeferenced prediction with explicit score semantics and lineage."""

    detection_id: str
    scene_id: str
    tile_id: str
    source_path: str
    band: str
    model_version: str
    processing_run_id: str
    row: float
    col: float
    x_m: float
    y_m: float
    lon: float
    lat: float
    width_px: float
    height_px: float
    score_raw: float
    score_calibrated: float | None
    score_semantics: str
    class_name: str
    orientation_rad: float | None
    attributes: dict[str, object]


def _finite(name: str, value: float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _stable_id(
    scene_id: str,
    band: str,
    model_version: str,
    processing_run_id: str,
    row: float,
    col: float,
    class_name: str,
) -> str:
    canonical = json.dumps(
        [
            scene_id,
            band,
            model_version,
            processing_run_id,
            round(row, 4),
            round(col, 4),
            class_name,
        ],
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def candidate_to_prediction(
    candidate: DetectionCandidate,
    tile: TileContext,
    *,
    band: str,
    model_version: str,
    processing_run_id: str,
) -> ScenePrediction:
    """Convert a tile-local candidate into scene pixels and EPSG:4326 coordinates."""
    if not tile.scene_id or not tile.tile_id or not processing_run_id or not model_version:
        raise ValueError("Scene, tile, model and processing-run IDs are required")
    if band not in {"VV", "VH"}:
        raise ValueError("band must be VV or VH")

    x = _finite("x_center", candidate.x_center)
    y = _finite("y_center", candidate.y_center)
    width = _finite("width", candidate.width)
    height = _finite("height", candidate.height)
    score = _finite("score_raw", candidate.score_raw)
    if width <= 0 or height <= 0:
        raise ValueError("Candidate width and height must be positive")
    if not 0.0 <= score <= 1.0:
        raise ValueError("score_raw must be in [0, 1]")
    if not 0 <= x < tile.width or not 0 <= y < tile.height:
        raise ValueError("Candidate centre lies outside its tile")
    if not candidate.class_name:
        raise ValueError("class_name must be non-empty")

    row = tile.row_off + y
    col = tile.col_off + x
    if not 0 <= row < tile.source_height or not 0 <= col < tile.source_width:
        raise ValueError("Candidate centre lies outside the source raster")

    try:
        from rasterio.transform import xy
        from rasterio.warp import transform as transform_coordinates
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Georeferenced predictions require Rasterio") from exc

    # Pixel coordinates use centre-of-pixel convention; affine transform is
    # supplied by the source tile, so offsets are not applied twice.
    px, py = xy(tile.transform, y, x, offset="center")
    if tile.crs is None:
        raise ValueError("Tile CRS is required for geographic predictions")
    lon_values, lat_values = transform_coordinates(
        tile.crs, "EPSG:4326", [float(px)], [float(py)]
    )
    lon, lat = float(lon_values[0]), float(lat_values[0])
    if not (-180 <= lon <= 180 and -90 <= lat <= 90):
        raise ValueError("Transformed geographic coordinates are invalid")

    orientation = candidate.orientation_rad
    if orientation is not None:
        orientation = _finite("orientation_rad", orientation)

    attrs = dict(candidate.attributes or {})
    return ScenePrediction(
        detection_id=_stable_id(
            tile.scene_id, band, model_version, processing_run_id,
            row, col, candidate.class_name,
        ),
        scene_id=tile.scene_id,
        tile_id=tile.tile_id,
        source_path=tile.source_path,
        band=band,
        model_version=model_version,
        processing_run_id=processing_run_id,
        row=row,
        col=col,
        x_m=float(px),
        y_m=float(py),
        lon=lon,
        lat=lat,
        width_px=width,
        height_px=height,
        score_raw=score,
        score_calibrated=None,
        score_semantics="uncalibrated_detector_score",
        class_name=candidate.class_name,
        orientation_rad=orientation,
        attributes=attrs,
    )


def _atomic_json(path: str | Path, payload: object) -> Path:
    """Write JSON atomically; never overwrite an existing immutable artifact."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite immutable output: {output}")
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        # A same-directory hard link publishes the complete file without
        # replacing a path created by another process in the meantime.
        # If the filesystem does not support hard links, fail safely.
        os.link(temporary_name, output)
        os.unlink(temporary_name)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return output


def write_predictions_json(
    predictions: Sequence[ScenePrediction],
    output_path: str | Path,
    *,
    manifest: dict[str, object],
) -> Path:
    """Write prediction records plus the run manifest as an immutable JSON artifact."""
    if not manifest:
        raise ValueError("A non-empty run manifest is required")
    records = [asdict(prediction) for prediction in predictions]
    ids = [record["detection_id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate detection IDs in output")
    return _atomic_json(
        output_path,
        {"schema_version": "1.0", "manifest": manifest, "predictions": records},
    )


def write_predictions_geojson(
    predictions: Sequence[ScenePrediction],
    output_path: str | Path,
    *,
    manifest: dict[str, object],
) -> Path:
    """Write WGS84 point GeoJSON with the complete prediction record in properties."""
    if not manifest:
        raise ValueError("A non-empty run manifest is required")
    ids = [prediction.detection_id for prediction in predictions]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate detection IDs in output")
    features = []
    for prediction in predictions:
        properties = asdict(prediction)
        properties.pop("lon")
        properties.pop("lat")
        features.append(
            {
                "type": "Feature",
                "id": prediction.detection_id,
                "geometry": {
                    "type": "Point",
                    "coordinates": [prediction.lon, prediction.lat],
                },
                "properties": properties,
            }
        )
    return _atomic_json(
        output_path,
        {
            "type": "FeatureCollection",
            "name": "PHANTOM predictions",
            "phantom_manifest": manifest,
            "features": features,
        },
    )


def _box_iou(a: ScenePrediction, b: ScenePrediction) -> float:
    """Axis-aligned pixel-box IoU; used only for duplicate suppression."""
    ax1, ay1 = a.col - a.width_px / 2, a.row - a.height_px / 2
    ax2, ay2 = a.col + a.width_px / 2, a.row + a.height_px / 2
    bx1, by1 = b.col - b.width_px / 2, b.row - b.height_px / 2
    bx2, by2 = b.col + b.width_px / 2, b.row + b.height_px / 2
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    union = a.width_px * a.height_px + b.width_px * b.height_px - intersection
    return intersection / union if union > 0 else 0.0


def deduplicate_predictions(
    predictions: Sequence[ScenePrediction],
    *,
    iou_threshold: float = 0.5,
) -> list[ScenePrediction]:
    """Greedy score-ordered suppression of same-class overlapping tile predictions."""
    if not math.isfinite(iou_threshold) or not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in (0, 1]")
    ordered = sorted(
        predictions,
        key=lambda p: (-p.score_raw, p.row, p.col, p.tile_id, p.detection_id),
    )
    kept: list[ScenePrediction] = []
    for candidate_prediction in ordered:
        duplicate = any(
            prior.class_name == candidate_prediction.class_name
            and prior.band == candidate_prediction.band
            and _box_iou(prior, candidate_prediction) >= iou_threshold
            for prior in kept
        )
        if not duplicate:
            kept.append(candidate_prediction)
    return sorted(kept, key=lambda p: (p.row, p.col, p.class_name, p.detection_id))


def run_full_scene_inference(
    raster_path: str | Path,
    *,
    scene_id: str,
    band: str,
    detector: TileDetector,
    output_json: str | Path,
    output_geojson: str | Path,
    processing_run_id: str,
    tile_size: int = 1024,
    overlap: int = 128,
    seed: int = 2026,
    config: dict[str, object] | None = None,
    iou_threshold: float = 0.5,
) -> dict[str, object]:
    """Stream a calibrated-Sigma0 dB raster through a detector and persist predictions."""
    import importlib.metadata
    import platform
    import subprocess
    import sys
    import time

    from phantom.data.raster_tiling import iter_sigma0_db_tiles

    source = Path(raster_path).resolve()
    json_path = Path(output_json).resolve()
    geojson_path = Path(output_geojson).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if json_path == geojson_path:
        raise ValueError("JSON and GeoJSON outputs must be different paths")
    if json_path.exists() or geojson_path.exists():
        raise FileExistsError("Refusing to overwrite existing prediction artifacts")
    if band not in {"VV", "VH"}:
        raise ValueError("band must be VV or VH")
    if not scene_id or not processing_run_id or not detector.model_version:
        raise ValueError("Scene, run and model identifiers are required")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    # Caller-supplied extras are allowed, but cannot contradict effective
    # arguments recorded by this run.
    effective_config = {
        **(config or {}),
        "band": band,
        "tile_size": tile_size,
        "overlap": overlap,
        "seed": seed,
        "iou_threshold": iou_threshold,
    }
    config_json = json.dumps(
        effective_config, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    config_hash = hashlib.sha256(config_json.encode("utf-8")).hexdigest()

    started = time.perf_counter()
    source_hash = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            source_hash.update(chunk)

    import rasterio

    with rasterio.open(source) as dataset:
        source_width = dataset.width
        source_height = dataset.height
        source_crs = dataset.crs
        source_transform = dataset.transform
        if source_crs is None:
            raise ValueError("Input raster has no CRS")
        if not source_crs.is_projected:
            raise ValueError("Input raster must use a projected CRS")
        linear_units = source_crs.linear_units
        if not linear_units or linear_units.lower() not in {
            "metre", "meter", "metres", "meters"
        }:
            raise ValueError("Input projected CRS must use metre units")

    predictions: list[ScenePrediction] = []
    tile_count = 0
    skipped_empty_tiles = 0
    candidate_count = 0

    for raster_tile in iter_sigma0_db_tiles(
        source, tile_size=tile_size, overlap=overlap, prefix=band
    ):
        tile_count += 1
        context = TileContext(
            scene_id=scene_id,
            tile_id=raster_tile.tile_id,
            row_off=raster_tile.row_off,
            col_off=raster_tile.col_off,
            height=raster_tile.height,
            width=raster_tile.width,
            source_width=source_width,
            source_height=source_height,
            transform=raster_tile.transform,
            crs=raster_tile.crs,
            source_path=str(source),
        )
        image = raster_tile.sigma0_linear
        if image.count() == 0:
            skipped_empty_tiles += 1
            continue

        candidates = detector.predict(image, band=band, tile=context)
        for candidate_item in candidates:
            candidate_count += 1
            predictions.append(
                candidate_to_prediction(
                    candidate_item,
                    context,
                    band=band,
                    model_version=detector.model_version,
                    processing_run_id=processing_run_id,
                )
            )

    deduplicated = deduplicate_predictions(
        predictions, iou_threshold=iou_threshold
    )

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[3],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None

    try:
        package_versions = {
            name: importlib.metadata.version(name)
            for name in ("numpy", "rasterio")
        }
    except importlib.metadata.PackageNotFoundError:
        package_versions = {"numpy": np.__version__}

    # Record adapter settings when available without requiring custom detectors
    # to implement the Ultralytics-specific attributes.
    detector_config = {
        "device": getattr(detector, "device", None),
        "imgsz": getattr(detector, "imgsz", None),
        "conf": getattr(detector, "conf", None),
        "iou": getattr(detector, "iou", None),
        "preprocessing": getattr(detector, "preprocessing_method", None),
        "masked_pixel_fill": getattr(detector, "masked_pixel_fill_method", None),
    }

    manifest: dict[str, object] = {
        "scene_id": scene_id,
        "band": band,
        "source_path": str(source),
        "source_sha256": source_hash.hexdigest(),
        "source_width": source_width,
        "source_height": source_height,
        "source_crs": str(source_crs),
        "source_transform": list(source_transform)[:6],
        "radiometry_assumption": "calibrated Sigma0 dB converted to linear power",
        "model_version": detector.model_version,
        "checkpoint_sha256": getattr(detector, "checkpoint_sha256", None),
        "detector_config": detector_config,
        "processing_run_id": processing_run_id,
        "config": effective_config,
        "config_sha256": config_hash,
        "seed": seed,
        "git_commit": commit,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "package_versions": package_versions,
        "tile_count": tile_count,
        "skipped_empty_tiles": skipped_empty_tiles,
        "candidate_count_before_deduplication": candidate_count,
        "prediction_count_after_deduplication": len(deduplicated),
        "duplicates_suppressed": candidate_count - len(deduplicated),
        "deduplication": "greedy axis-aligned pixel-box IoU NMS across different tiles",
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "score_semantics": "uncalibrated detector score; not a probability or p-value",
        "warnings": [
            "No detector accuracy is implied by successful pipeline execution.",
            "Overlap suppression approximates boxes as axis-aligned; orientation is not used.",
            (
                "The detector preprocessing is an implementation choice and is not "
                "evidence of SAR-domain calibration."
            ),
        ],
    }

    write_predictions_json(deduplicated, json_path, manifest=manifest)
    try:
        write_predictions_geojson(
            deduplicated, geojson_path, manifest=manifest
        )
    except BaseException:
        # Avoid leaving a misleading half-complete output pair.
        try:
            json_path.unlink()
        except FileNotFoundError:
            pass
        raise

    return manifest
