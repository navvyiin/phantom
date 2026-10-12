"""Geospatial integrity checks for scene annotations."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def validate_annotation_coordinates(
    longitudes: Sequence[float],
    latitudes: Sequence[float],
    scene_rows: Sequence[int],
    scene_columns: Sequence[int],
    *,
    raster_crs: Any,
    raster_transform: Any,
    raster_width: int,
    raster_height: int,
    tolerance_pixels: float = 2.0,
) -> dict[str, Any]:
    """Compare geographic annotation positions with recorded zero-based pixels.

    Residuals are recorded pixel index minus the pixel index derived from
    longitude/latitude. A correct zero-based convention should have residuals
    close to zero; a one-based convention typically has residuals near -1.

    This validates coordinate consistency only, not annotation labels or
    vessel-detection performance.
    """
    try:
        from rasterio.crs import CRS
        from rasterio.transform import rowcol
        from rasterio.warp import transform
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Annotation coordinate validation requires Rasterio; install the geo extra."
        ) from exc

    arrays = [
        np.asarray(longitudes, dtype=np.float64),
        np.asarray(latitudes, dtype=np.float64),
        np.asarray(scene_rows, dtype=np.float64),
        np.asarray(scene_columns, dtype=np.float64),
    ]
    if any(array.ndim != 1 for array in arrays):
        raise ValueError("Coordinate and pixel-index inputs must be one-dimensional")
    if len({array.size for array in arrays}) != 1:
        raise ValueError("Coordinate and pixel-index inputs must have equal lengths")
    if not np.isfinite(tolerance_pixels) or tolerance_pixels < 0:
        raise ValueError("tolerance_pixels must be finite and non-negative")
    if raster_width <= 0 or raster_height <= 0:
        raise ValueError("Raster width and height must be positive")

    lon, lat, rows, columns = arrays
    if not np.all(np.isfinite(np.concatenate(arrays))):
        raise ValueError("Coordinates and pixel indices must all be finite")
    if np.any((lon < -180) | (lon > 180)) or np.any((lat < -90) | (lat > 90)):
        raise ValueError("Longitude or latitude is outside valid geographic bounds")
    if np.any(rows != np.floor(rows)) or np.any(columns != np.floor(columns)):
        raise ValueError("Scene row and column values must be integer-valued")

    count = int(lon.size)
    if count == 0:
        raise ValueError("At least one annotation is required")

    source_crs = CRS.from_epsg(4326)
    destination_crs = CRS.from_user_input(raster_crs)
    if destination_crs is None:
        raise ValueError("Raster CRS is required")

    xs, ys = transform(
        source_crs,
        destination_crs,
        lon.tolist(),
        lat.tolist(),
    )
    # Annotation coordinates in this dataset align with integer pixel-grid
    # coordinates. Use nearest-integer mapping to avoid floor() turning tiny
    # floating-point errors (for example, 7845.9999998) into a false -1 shift.
    def nearest_pixel(value):
        return np.floor(np.asarray(value) + 0.5).astype(np.int64)

    predicted_rows, predicted_columns = rowcol(
        raster_transform,
        xs,
        ys,
        op=nearest_pixel,
    )
    predicted_rows = np.asarray(predicted_rows, dtype=np.int64)
    predicted_columns = np.asarray(predicted_columns, dtype=np.int64)

    row_residuals = rows - predicted_rows
    column_residuals = columns - predicted_columns
    in_bounds = (
        (predicted_rows >= 0)
        & (predicted_rows < raster_height)
        & (predicted_columns >= 0)
        & (predicted_columns < raster_width)
    )
    within_tolerance = (
        (np.abs(row_residuals) <= tolerance_pixels)
        & (np.abs(column_residuals) <= tolerance_pixels)
    )

    def residual_summary(values: np.ndarray) -> dict[str, float]:
        return {
            "median": float(np.median(values)),
            "median_absolute": float(np.median(np.abs(values))),
            "max_absolute": float(np.max(np.abs(values))),
        }

    return {
        "annotation_count": count,
        "raster_crs": destination_crs.to_string(),
        "raster_width": int(raster_width),
        "raster_height": int(raster_height),
        "tolerance_pixels": float(tolerance_pixels),
        "predicted_pixels_in_bounds": int(np.count_nonzero(in_bounds)),
        "predicted_pixels_out_of_bounds": int(np.count_nonzero(~in_bounds)),
        "within_tolerance_both_axes": int(np.count_nonzero(within_tolerance)),
        "exact_pixel_matches_both_axes": int(
            np.count_nonzero((row_residuals == 0) & (column_residuals == 0))
        ),
        "row_exact_matches": int(np.count_nonzero(row_residuals == 0)),
        "column_exact_matches": int(np.count_nonzero(column_residuals == 0)),
        "row_residual_recorded_minus_predicted": residual_summary(row_residuals),
        "column_residual_recorded_minus_predicted": residual_summary(column_residuals),
        "one_based_row_hypothesis_median_residual": float(
            np.median(row_residuals - 1)
        ),
        "one_based_column_hypothesis_median_residual": float(
            np.median(column_residuals - 1)
        ),
    }
