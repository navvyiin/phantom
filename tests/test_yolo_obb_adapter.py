"""Tests for the Ultralytics OBB adapter using mocked model results."""

import hashlib

import numpy as np
import pytest

from phantom.detection.inference import TileContext
from phantom.detection.yolo_obb_adapter import UltralyticsOBBDetector


class FakeBoxes:
    def __init__(self):
        self.xywhr = np.array([[12.0, 15.0, 8.0, 4.0, 0.25]])
        self.conf = np.array([0.91])
        self.cls = np.array([0.0])


class FakeResult:
    obb = FakeBoxes()
    names = {0: "vessel"}


class FakeModel:
    def __init__(self):
        self.kwargs = None

    def predict(self, **kwargs):
        self.kwargs = kwargs
        return [FakeResult()]


@pytest.fixture
def tile():
    from rasterio.transform import from_origin

    return TileContext(
        scene_id="scene-test",
        tile_id="VV_000000",
        row_off=0,
        col_off=0,
        height=32,
        width=32,
        source_width=32,
        source_height=32,
        transform=from_origin(500000, 1000000, 10, 10),
        crs="EPSG:32631",
        source_path="synthetic.tif",
    )


def test_adapter_maps_obb_output_to_candidates(tile):
    model = FakeModel()
    detector = UltralyticsOBBDetector(
        "mock-checkpoint.pt", model=model, imgsz=128
    )
    image = np.ma.array(np.full((32, 32), 0.01, dtype=np.float32))
    candidates = detector.predict(image, band="VV", tile=tile)

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.x_center == pytest.approx(12.0)
    assert candidate.y_center == pytest.approx(15.0)
    assert candidate.width == pytest.approx(8.0)
    assert candidate.height == pytest.approx(4.0)
    assert candidate.orientation_rad == pytest.approx(0.25)
    assert candidate.score_raw == pytest.approx(0.91)
    assert candidate.class_name == "vessel"
    assert model.kwargs["source"].shape == (32, 32, 3)
    assert candidate.attributes["masked_pixel_fill"] == (
        "median_scaled_valid_pixels"
    )


def test_adapter_returns_empty_for_fully_masked_tile(tile):
    detector = UltralyticsOBBDetector(
        "mock-checkpoint.pt", model=FakeModel(), imgsz=128
    )
    image = np.ma.masked_all((32, 32), dtype=np.float32)
    assert detector.predict(image, band="VV", tile=tile) == []


def test_adapter_rejects_non_positive_valid_power(tile):
    detector = UltralyticsOBBDetector(
        "mock-checkpoint.pt", model=FakeModel(), imgsz=128
    )
    image = np.ma.array(np.full((32, 32), 0.0, dtype=np.float32))
    with pytest.raises(ValueError, match="positive"):
        detector.predict(image, band="VV", tile=tile)


def test_adapter_rejects_non_obb_result(tile):
    class NonObbResult:
        obb = None

    class NonObbModel:
        def predict(self, **kwargs):
            return [NonObbResult()]

    detector = UltralyticsOBBDetector(
        "mock-checkpoint.pt", model=NonObbModel(), imgsz=128
    )
    image = np.ma.array(np.full((32, 32), 0.01, dtype=np.float32))
    with pytest.raises(ValueError, match="no OBB"):
        detector.predict(image, band="VV", tile=tile)


def test_masked_pixels_are_filled_without_invalid_cast(tile):
    import warnings

    model = FakeModel()
    detector = UltralyticsOBBDetector(
        "mock-checkpoint.pt", model=model, imgsz=128
    )

    values = np.linspace(0.001, 1.0, 32 * 32, dtype=np.float32).reshape(32, 32)
    mask = np.zeros((32, 32), dtype=bool)
    mask[0, 0] = True
    mask[1, 1] = True
    image = np.ma.array(values, mask=mask)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        candidates = detector.predict(image, band="VV", tile=tile)

    assert len(candidates) == 1
    rgb = model.kwargs["source"]
    assert rgb.dtype == np.uint8
    assert np.isfinite(rgb).all()
    assert np.all(rgb[0, 0] == rgb[1, 1])
    assert not any(
        issubclass(item.category, RuntimeWarning) for item in caught
    )

    attributes = candidates[0].attributes
    assert attributes["preprocessing_low_linear_power"] > 0
    assert (
        attributes["preprocessing_high_linear_power"]
        >= attributes["preprocessing_low_linear_power"]
    )
    assert 0 <= attributes["masked_pixel_fill_value_uint8"] <= 255

def test_adapter_records_checkpoint_sha256(tmp_path, tile):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"test checkpoint contents")

    expected = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    detector = UltralyticsOBBDetector(
        checkpoint,
        model=FakeModel(),
        imgsz=128,
    )

    assert detector.checkpoint_sha256 == expected


def test_adapter_reports_missing_hash_for_injected_model(tile):
    detector = UltralyticsOBBDetector(
        "mock-checkpoint.pt",
        model=FakeModel(),
        imgsz=128,
    )

    assert detector.checkpoint_sha256 is None


def test_adapter_requires_existing_checkpoint_without_injected_model(
    tmp_path,
):
    checkpoint = tmp_path / "missing.pt"

    with pytest.raises(FileNotFoundError):
        UltralyticsOBBDetector(checkpoint)
