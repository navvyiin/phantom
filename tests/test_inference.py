"""Tests for geospatial prediction contracts and immutable output writers."""

import json
from dataclasses import replace

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from phantom.detection.inference import (
    DetectionCandidate,
    TileContext,
    candidate_to_prediction,
    deduplicate_predictions,
    run_full_scene_inference,
    write_predictions_geojson,
    write_predictions_json,
)


@pytest.fixture
def tile():
    return TileContext(
        scene_id="scene-test",
        tile_id="VV_000000",
        row_off=100,
        col_off=200,
        height=64,
        width=64,
        source_width=512,
        source_height=512,
        transform=from_origin(500000, 1000000, 10, 10),
        crs="EPSG:32631",
        source_path="scene/VV_dB.tif",
    )


def candidate(**overrides):
    values = {
        "x_center": 10.5,
        "y_center": 20.5,
        "width": 8,
        "height": 4,
        "score_raw": 0.8,
    }
    values.update(overrides)
    return DetectionCandidate(**values)


def test_candidate_conversion_preserves_scene_and_tile_provenance(tile):
    prediction = candidate_to_prediction(
        candidate(),
        tile,
        band="VV",
        model_version="test-model",
        processing_run_id="run-001",
    )
    assert prediction.row == pytest.approx(120.5)
    assert prediction.col == pytest.approx(210.5)
    assert prediction.tile_id == tile.tile_id
    assert prediction.scene_id == tile.scene_id
    assert prediction.model_version == "test-model"
    assert prediction.score_raw == pytest.approx(0.8)
    assert prediction.score_calibrated is None
    assert prediction.score_semantics == "uncalibrated_detector_score"
    assert -180 <= prediction.lon <= 180
    assert -90 <= prediction.lat <= 90


def test_candidate_orientation_is_preserved(tile):
    prediction = candidate_to_prediction(
        candidate(orientation_rad=0.25),
        tile,
        band="VV",
        model_version="test-model",
        processing_run_id="run-001",
    )
    assert prediction.orientation_rad == pytest.approx(0.25)


def test_stable_id_is_repeatable(tile):
    args = dict(band="VV", model_version="m1", processing_run_id="r1")
    first = candidate_to_prediction(candidate(), tile, **args)
    second = candidate_to_prediction(candidate(), tile, **args)
    assert first.detection_id == second.detection_id


@pytest.mark.parametrize(
    "overrides",
    [
        {"x_center": -1},
        {"y_center": 64},
        {"width": 0},
        {"height": -1},
        {"score_raw": 1.1},
        {"score_raw": float("nan")},
        {"x_center": float("inf")},
    ],
)
def test_invalid_candidate_is_rejected(tile, overrides):
    with pytest.raises(ValueError):
        candidate_to_prediction(
            candidate(**overrides),
            tile,
            band="VV",
            model_version="m1",
            processing_run_id="r1",
        )


def test_invalid_band_is_rejected(tile):
    with pytest.raises(ValueError, match="band"):
        candidate_to_prediction(
            candidate(),
            tile,
            band="HH",
            model_version="m1",
            processing_run_id="r1",
        )


def test_json_writer_round_trip_and_refuses_overwrite(tile, tmp_path):
    prediction = candidate_to_prediction(
        candidate(),
        tile,
        band="VV",
        model_version="m1",
        processing_run_id="r1",
    )
    output = tmp_path / "predictions.json"
    write_predictions_json([prediction], output, manifest={"seed": 2026})
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["predictions"][0]["detection_id"] == prediction.detection_id
    assert data["manifest"]["seed"] == 2026
    with pytest.raises(FileExistsError):
        write_predictions_json([prediction], output, manifest={"seed": 2026})


def test_geojson_writer_uses_wgs84_point_and_preserves_properties(tile, tmp_path):
    prediction = candidate_to_prediction(
        candidate(),
        tile,
        band="VV",
        model_version="m1",
        processing_run_id="r1",
    )
    output = tmp_path / "predictions.geojson"
    write_predictions_geojson([prediction], output, manifest={"run": "r1"})
    data = json.loads(output.read_text(encoding="utf-8"))
    feature = data["features"][0]
    assert feature["id"] == prediction.detection_id
    assert feature["geometry"]["type"] == "Point"
    assert feature["geometry"]["coordinates"] == [prediction.lon, prediction.lat]
    assert feature["properties"]["tile_id"] == prediction.tile_id
    assert data["phantom_manifest"]["run"] == "r1"


def test_writers_reject_duplicate_ids(tile, tmp_path):
    prediction = candidate_to_prediction(
        candidate(),
        tile,
        band="VV",
        model_version="m1",
        processing_run_id="r1",
    )
    with pytest.raises(ValueError, match="Duplicate"):
        write_predictions_json(
            [prediction, prediction],
            tmp_path / "dup.json",
            manifest={"run": "r1"},
        )


class _SyntheticDetector:
    """Deterministic detector that reports one fixed scene-coordinate target."""

    model_version = "synthetic-test-detector-v1"

    def predict(self, image, *, band, tile):
        global_col = 20.0
        global_row = 20.0
        if (
            tile.col_off <= global_col < tile.col_off + tile.width
            and tile.row_off <= global_row < tile.row_off + tile.height
        ):
            return [
                DetectionCandidate(
                    x_center=global_col - tile.col_off,
                    y_center=global_row - tile.row_off,
                    width=8.0,
                    height=6.0,
                    score_raw=0.9,
                    class_name="synthetic_vessel",
                )
            ]
        return []


def _write_db_raster(path, *, width, height, data=None):
    if data is None:
        data = np.full((height, width), -10.0, dtype=np.float32)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=1,
        dtype="float32",
        crs="EPSG:32631",
        transform=from_origin(500000, 1000000, 10, 10),
        nodata=-9999.0,
    ) as dataset:
        dataset.write(data, 1)


class _ConfiguredSyntheticDetector(_SyntheticDetector):
    """Synthetic detector exposing explicit, auditable configuration metadata."""

    model_version = "configured-synthetic-test-detector-v1"
    checkpoint_sha256 = "a" * 64
    device = "cpu"
    imgsz = 1024
    conf = 0.25
    iou = 0.7
    preprocessing_method = "test_preprocessing_method"
    masked_pixel_fill_method = "test_masked_fill_method"


def test_manifest_records_explicit_detector_metadata(tmp_path):
    source = tmp_path / "configured_scene.tif"
    output_json = tmp_path / "configured_predictions.json"
    output_geojson = tmp_path / "configured_predictions.geojson"
    _write_db_raster(source, width=16, height=16)

    manifest = run_full_scene_inference(
        source,
        scene_id="configured-scene",
        band="VV",
        detector=_ConfiguredSyntheticDetector(),
        output_json=output_json,
        output_geojson=output_geojson,
        processing_run_id="configured-run-001",
        tile_size=16,
        overlap=0,
        seed=2026,
    )

    assert manifest["checkpoint_sha256"] == "a" * 64
    assert manifest["detector_config"] == {
        "device": "cpu",
        "imgsz": 1024,
        "conf": 0.25,
        "iou": 0.7,
        "preprocessing": "test_preprocessing_method",
        "masked_pixel_fill": "test_masked_fill_method",
    }


def test_full_scene_pipeline_streams_and_deduplicates(tmp_path):
    source = tmp_path / "synthetic_scene.tif"
    output_json = tmp_path / "predictions.json"
    output_geojson = tmp_path / "predictions.geojson"
    _write_db_raster(source, width=40, height=40)

    manifest = run_full_scene_inference(
        source,
        scene_id="synthetic-scene",
        band="VV",
        detector=_SyntheticDetector(),
        output_json=output_json,
        output_geojson=output_geojson,
        processing_run_id="synthetic-run-001",
        tile_size=24,
        overlap=8,
        seed=2026,
    )

    json_data = json.loads(output_json.read_text(encoding="utf-8"))
    geojson_data = json.loads(output_geojson.read_text(encoding="utf-8"))

    assert manifest["tile_count"] == 4
    assert manifest["candidate_count_before_deduplication"] == 4
    assert manifest["prediction_count_after_deduplication"] == 1
    assert manifest["duplicates_suppressed"] == 3
    assert manifest["checkpoint_sha256"] is None
    assert manifest["detector_config"]["device"] is None
    assert manifest["detector_config"]["preprocessing"] is None

    assert len(json_data["predictions"]) == 1
    assert len(geojson_data["features"]) == 1

    prediction = json_data["predictions"][0]
    assert prediction["scene_id"] == "synthetic-scene"
    assert prediction["processing_run_id"] == "synthetic-run-001"
    assert prediction["score_calibrated"] is None
    assert prediction["score_semantics"] == "uncalibrated_detector_score"

    assert geojson_data["features"][0]["geometry"]["type"] == "Point"
    assert len(manifest["source_sha256"]) == 64
    assert len(manifest["config_sha256"]) == 64
    assert manifest["radiometry_assumption"] == (
        "calibrated Sigma0 dB converted to linear power"
    )

    with pytest.raises(FileExistsError):
        run_full_scene_inference(
            source,
            scene_id="synthetic-scene",
            band="VV",
            detector=_SyntheticDetector(),
            output_json=output_json,
            output_geojson=output_geojson,
            processing_run_id="synthetic-run-002",
            tile_size=24,
            overlap=8,
        )


def test_deduplication_suppresses_same_tile_duplicates(tile):
    first = candidate_to_prediction(
        candidate(),
        tile,
        band="VV",
        model_version="m1",
        processing_run_id="r1",
    )
    second = replace(
        first,
        detection_id="synthetic-second-id",
        score_raw=0.7,
    )
    result = deduplicate_predictions([first, second], iou_threshold=0.5)
    assert len(result) == 1
    assert result[0].score_raw == pytest.approx(0.8)


def test_explicit_run_config_overrides_conflicting_extra_config(tmp_path):
    source = tmp_path / "config_scene.tif"
    _write_db_raster(
        source,
        width=8,
        height=8,
        data=np.full((8, 8), -10.0, dtype=np.float32),
    )

    output_json = tmp_path / "config_predictions.json"
    output_geojson = tmp_path / "config_predictions.geojson"
    manifest = run_full_scene_inference(
        source,
        scene_id="config-scene",
        band="VV",
        detector=_SyntheticDetector(),
        output_json=output_json,
        output_geojson=output_geojson,
        processing_run_id="config-run",
        tile_size=8,
        overlap=0,
        seed=2026,
        config={"band": "VH", "seed": 99, "custom_option": "retained"},
    )

    assert manifest["config"]["band"] == "VV"
    assert manifest["config"]["seed"] == 2026
    assert manifest["config"]["custom_option"] == "retained"
