"""Deterministic, windowed tiling for calibrated Sigma0 dB rasters."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from phantom.physics.radiometry import sigma0_db_to_linear


@dataclass(frozen=True)
class Sigma0RasterTile:
    """One linear-power raster tile with source and geospatial provenance."""

    tile_id: str
    sigma0_linear: np.ma.MaskedArray
    transform: object
    crs: object
    source_path: str
    row_off: int
    col_off: int
    height: int
    width: int
    source_width: int
    source_height: int


def _tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
    """Return deterministic starts that cover an axis, including its final edge."""
    last_start = max(0, length - tile_size)
    starts = list(range(0, last_start + 1, stride))
    if not starts or starts[-1] != last_start:
        starts.append(last_start)
    return sorted(set(starts))


def iter_sigma0_db_tiles(
    path: str | Path,
    *,
    tile_size: int = 1024,
    overlap: int = 128,
    prefix: str = "tile",
) -> Iterator[Sigma0RasterTile]:
    """Yield bounded tiles from an already-calibrated Sigma0 dB raster.

    Tiles are emitted in deterministic row-major order. Edge tiles may overlap
    more than the requested amount so the final row and column are fully covered.

    Only one tile is read and converted at a time. The source dataset remains
    open during iteration, and its NoData masks and spatial transforms are
    preserved. This function does not calibrate raw Sentinel-1 digital numbers.
    """
    for name, value in (("tile_size", tile_size), ("overlap", overlap)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")

    if tile_size < 1:
        raise ValueError("tile_size must be positive")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError("overlap must satisfy 0 <= overlap < tile_size")
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("prefix must be a non-empty string")

    try:
        import rasterio
        from rasterio.windows import Window
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Raster tiling requires the geo extra (Rasterio)"
        ) from exc

    source_path = Path(path)
    stride = tile_size - overlap
    tile_index = 0

    with rasterio.open(source_path) as src:
        row_starts = _tile_starts(src.height, tile_size, stride)
        col_starts = _tile_starts(src.width, tile_size, stride)

        for row_off in row_starts:
            for col_off in col_starts:
                height = min(tile_size, src.height - row_off)
                width = min(tile_size, src.width - col_off)
                window = Window(
                    col_off=col_off,
                    row_off=row_off,
                    width=width,
                    height=height,
                )

                values_db = src.read(1, window=window, masked=True)
                sigma0_linear = sigma0_db_to_linear(
                    values_db,
                    nodata=src.nodata,
                )

                yield Sigma0RasterTile(
                    tile_id=f"{prefix}_{tile_index:06d}",
                    sigma0_linear=sigma0_linear,
                    transform=src.window_transform(window),
                    crs=src.crs,
                    source_path=str(source_path.resolve()),
                    row_off=row_off,
                    col_off=col_off,
                    height=height,
                    width=width,
                    source_width=src.width,
                    source_height=src.height,
                )
                tile_index += 1
