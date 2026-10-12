import pytest
from rasterio.transform import from_origin

from phantom.data.annotation_validation import validate_annotation_coordinates


def test_annotation_coordinates_match_zero_based_pixels():
    # Geographic raster: each pixel is 0.1 degrees wide and high.
    transform = from_origin(0.0, 10.0, 0.1, 0.1)
    rows = [2, 4, 7]
    columns = [3, 5, 8]
    # Coordinates lie exactly on the grid positions for the expected
    # integer indices under this test's deliberately simple affine transform.
    longitudes = [0.3, 0.5, 0.8]
    latitudes = [9.8, 9.6, 9.3]

    result = validate_annotation_coordinates(
        longitudes,
        latitudes,
        rows,
        columns,
        raster_crs="EPSG:4326",
        raster_transform=transform,
        raster_width=10,
        raster_height=10,
    )

    assert result["annotation_count"] == 3
    assert result["predicted_pixels_in_bounds"] == 3
    assert result["within_tolerance_both_axes"] == 3
    assert result["row_residual_recorded_minus_predicted"]["max_absolute"] == 0
    assert result["column_residual_recorded_minus_predicted"]["max_absolute"] == 0
    assert result["one_based_row_hypothesis_median_residual"] == -1
    assert result["one_based_column_hypothesis_median_residual"] == -1


def test_annotation_coordinate_validation_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="equal lengths"):
        validate_annotation_coordinates(
            [0.5, 0.6],
            [9.5],
            [2, 3],
            [2, 3],
            raster_crs="EPSG:4326",
            raster_transform=from_origin(0, 10, 0.1, 0.1),
            raster_width=10,
            raster_height=10,
        )


def test_annotation_coordinate_validation_rejects_invalid_geography():
    with pytest.raises(ValueError, match="valid geographic bounds"):
        validate_annotation_coordinates(
            [200],
            [5],
            [2],
            [2],
            raster_crs="EPSG:4326",
            raster_transform=from_origin(0, 10, 0.1, 0.1),
            raster_width=10,
            raster_height=10,
        )


def test_annotation_coordinate_validation_rejects_empty_input():
    with pytest.raises(ValueError, match="At least one annotation"):
        validate_annotation_coordinates(
            [],
            [],
            [],
            [],
            raster_crs="EPSG:4326",
            raster_transform=from_origin(0, 10, 0.1, 0.1),
            raster_width=10,
            raster_height=10,
        )
