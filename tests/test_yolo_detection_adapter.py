
"""Tests for the Ultralytics axis-aligned detection adapter."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from affine import Affine

from phantom.detection.inference import TileContext
from phantom.detection.yolo_detection_adapter import (
    UltralyticsDetectionDetector,
)


class _FakeTensor:
    def __init__(self, values):
        self._values = np.asarray(values)

    def cpu(self):
        return self

    def numpy(self):
        return self._values


class _FakeModel:
    def __init__(self, results=None):
        self.results = results
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return self.results


def _tile(width=32, height=32):
    return TileContext(
        scene_id="test-scene",
        tile_id="tile-001",
        row_off=0,
        col_off=0,
        width=width,
        height=height,
        source_width=width,
        source_height=height,
        transform=Affine(10, 0, 500000, 0, -10, 5000000),
        crs="EPSG:32631",
        source_path=Path("test-scene.tif"),
    )


def _result(xywh=None, conf=None, cls=None, names=None):
    boxes = None
    if xywh is not None:
        boxes = SimpleNamespace(
            xywh=_FakeTensor(xywh),
            conf=_FakeTensor(conf),
            cls=_FakeTensor(cls) if cls is not None else None,
        )
    return SimpleNamespace(
        boxes=boxes,
        names=names or {0: "ship"},
    )


def _detector(model=None):
    return UltralyticsDetectionDetector(
        "unused.pt",
        model=model if model is not None else _FakeModel([]),
    )


def test_maps_axis_aligned_boxes_and_records_preprocessing():
    result = _result(
        xywh=[[12.0, 14.0, 8.0, 6.0]],
        conf=[0.91],
        cls=[0],
    )
    model = _FakeModel([result])
    detector = UltralyticsDetectionDetector(
        "fake-checkpoint.pt",
        model=model,
        device="cpu",
        imgsz=640,
    )
    image = np.ma.array(
        np.arange(1, 1025, dtype=np.float32).reshape(32, 32)
    )

    candidates = detector.predict(
        image, band="VV", tile=_tile()
    )

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.x_center == pytest.approx(12.0)
    assert candidate.y_center == pytest.approx(14.0)
    assert candidate.width == pytest.approx(8.0)
    assert candidate.height == pytest.approx(6.0)
    assert candidate.score_raw == pytest.approx(0.91)
    assert candidate.class_name == "ship"
    assert candidate.orientation_rad is None
    assert candidate.attributes["box_format"] == "axis_aligned_xywh"
    assert candidate.attributes["preprocessing"] == (
        "linear_power_percentile_1_99_to_uint8_rgb"
    )

    call = model.calls[0]
    assert call["source"].shape == (32, 32, 3)
    assert call["source"].dtype == np.uint8
    assert call["imgsz"] == 640
    assert call["conf"] == pytest.approx(0.25)
    assert call["iou"] == pytest.approx(0.7)
    assert call["device"] == "cpu"


def test_returns_empty_for_fully_masked_tile():
    model = _FakeModel([])
    detector = _detector(model)
    image = np.ma.masked_all((32, 32), dtype=np.float32)

    assert detector.predict(
        image, band="VV", tile=_tile()
    ) == []
    assert model.calls == []


def test_returns_empty_when_model_has_no_results():
    model = _FakeModel([])
    detector = _detector(model)
    image = np.ma.array(
        np.ones((32, 32), dtype=np.float32)
    )

    assert detector.predict(
        image, band="VV", tile=_tile()
    ) == []


def test_raises_if_detection_result_has_no_boxes():
    model = _FakeModel([_result()])
    detector = _detector(model)
    image = np.ma.array(
        np.ones((32, 32), dtype=np.float32)
    )

    with pytest.raises(
        ValueError, match="no axis-aligned boxes"
    ):
        detector.predict(image, band="VV", tile=_tile())


@pytest.mark.parametrize("band", ["HH", "HV", ""])
def test_rejects_unsupported_band(band):
    detector = _detector()
    image = np.ma.array(
        np.ones((32, 32), dtype=np.float32)
    )

    with pytest.raises(ValueError, match="band"):
        detector.predict(image, band=band, tile=_tile())


def test_rejects_non_positive_valid_power():
    detector = _detector()
    image = np.ma.array(
        np.zeros((32, 32), dtype=np.float32)
    )

    with pytest.raises(ValueError, match="must be positive"):
        detector.predict(image, band="VV", tile=_tile())


def test_checkpoint_hash_is_recorded(tmp_path: Path):
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"deterministic fake checkpoint")
    detector = UltralyticsDetectionDetector(
        checkpoint, model=_FakeModel([])
    )

    expected = hashlib.sha256(
        checkpoint.read_bytes()
    ).hexdigest()

    assert detector.checkpoint_sha256 == expected


def test_model_output_lengths_are_validated():
    result = _result(
        xywh=[[12.0, 14.0, 8.0, 6.0]],
        conf=[0.9, 0.8],
        cls=[0],
    )
    detector = _detector(_FakeModel([result]))
    image = np.ma.array(
        np.ones((32, 32), dtype=np.float32)
    )

    with pytest.raises(ValueError, match="lengths differ"):
        detector.predict(image, band="VV", tile=_tile())


@pytest.mark.parametrize(
    "shape",
    [(31, 32), (32, 31), (33, 32), (32, 33)],
)
def test_rejects_image_tile_shape_mismatch(shape):
    model = _FakeModel([])
    detector = _detector(model)
    image = np.ma.array(
        np.ones(shape, dtype=np.float32)
    )

    with pytest.raises(
        ValueError, match="does not match TileContext"
    ):
        detector.predict(image, band="VV", tile=_tile())

    assert model.calls == []


def test_rejects_three_dimensional_input():
    model = _FakeModel([])
    detector = _detector(model)
    image = np.ma.array(
        np.ones((32, 32, 3), dtype=np.float32)
    )

    with pytest.raises(
        ValueError, match="2D single-band"
    ):
        detector.predict(image, band="VV", tile=_tile())

    assert model.calls == []


def test_nonfinite_pixels_are_excluded_from_scaling():
    model = _FakeModel([])
    detector = _detector(model)

    image = np.ma.array(
        np.linspace(
            1.0, 100.0, 1024, dtype=np.float32
        ).reshape(32, 32)
    )
    image[0, 0] = np.nan
    image[0, 1] = np.inf
    image[0, 2] = -np.inf

    assert detector.predict(
        image, band="VV", tile=_tile()
    ) == []

    rgb = model.calls[0]["source"]

    assert rgb.shape == (32, 32, 3)
    assert rgb.dtype == np.uint8
    assert np.array_equal(rgb[:, :, 0], rgb[:, :, 1])
    assert np.array_equal(rgb[:, :, 1], rgb[:, :, 2])

    valid = np.isfinite(image.data)
    expected_fill = int(np.median(rgb[:, :, 0][valid]))

    assert np.all(
        rgb[0, 0:3, 0] == expected_fill
    )


def test_masked_pixel_uses_median_scaled_fill():
    model = _FakeModel([])
    detector = _detector(model)

    image = np.ma.array(
        np.arange(
            1, 1025, dtype=np.float32
        ).reshape(32, 32)
    )
    image[5, 6] = np.ma.masked

    detector.predict(image, band="VV", tile=_tile())

    rgb = model.calls[0]["source"]
    valid = ~np.ma.getmaskarray(image)

    expected_fill = int(np.median(rgb[:, :, 0][valid]))

    assert np.all(rgb[5, 6] == expected_fill)


def test_all_nonfinite_pixels_skip_model():
    model = _FakeModel([])
    detector = _detector(model)

    image = np.ma.array(
        np.full((32, 32), np.nan, dtype=np.float32)
    )

    assert detector.predict(
        image, band="VV", tile=_tile()
    ) == []
    assert model.calls == []


def test_constant_positive_intensity_produces_zero_image():
    model = _FakeModel([])
    detector = _detector(model)

    image = np.ma.array(
        np.full((32, 32), 5.0, dtype=np.float32)
    )

    assert detector.predict(
        image, band="VV", tile=_tile()
    ) == []

    assert len(model.calls) == 1
    rgb = model.calls[0]["source"]

    assert rgb.dtype == np.uint8
    assert rgb.shape == (32, 32, 3)
    assert np.count_nonzero(rgb) == 0
