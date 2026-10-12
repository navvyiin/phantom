"""Windowed reads of calibrated Sentinel-1 Sigma0 dB rasters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from phantom.physics.radiometry import sigma0_db_to_linear


@dataclass(frozen=True)
class Sigma0RasterWindow:
    """Linear Sigma0 power and spatial provenance for one raster window."""

    sigma0_linear: np.ma.MaskedArray
    transform: object
    crs: object
    source_path: str
    row_off: int
    col_off: int
    height: int
    width: int
    source_nodata: float | None
    source_width: int
    source_height: int


def read_sigma0_db_window(
    path: str | Path,
    *,
    row_off: int,
    col_off: int,
    height: int,
    width: int,
) -> Sigma0RasterWindow:
    """Read a bounded window of calibrated Sigma0 dB and convert it to linear power.

    Rasterio's read mask is preserved. The source is assumed to contain already-
    calibrated Sigma0 in dB; raw digital numbers and log-amplitude products must
    not be passed to this function.

    Only the requested window is read into memory.
    """
    try:
        import rasterio
        from rasterio.windows import Window
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Windowed SAR raster reads require the geo extra (Rasterio)"
        ) from exc

    offsets_and_sizes = {
        "row_off": row_off,
        "col_off": col_off,
        "height": height,
        "width": width,
    }
    for name, value in offsets_and_sizes.items():
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")

    if row_off < 0 or col_off < 0:
        raise ValueError("Window offsets must be non-negative")
    if height <= 0 or width <= 0:
        raise ValueError("Window height and width must be positive")

    source_path = Path(path)
    with rasterio.open(source_path) as src:
        if row_off + height > src.height or col_off + width > src.width:
            raise ValueError("Requested window extends beyond raster bounds")

        window = Window(
            col_off=col_off,
            row_off=row_off,
            width=width,
            height=height,
        )
        values_db = src.read(1, window=window, masked=True)
        sigma0_linear = sigma0_db_to_linear(values_db, nodata=src.nodata)

        return Sigma0RasterWindow(
            sigma0_linear=sigma0_linear,
            transform=src.window_transform(window),
            crs=src.crs,
            source_path=str(source_path.resolve()),
            row_off=int(row_off),
            col_off=int(col_off),
            height=int(height),
            width=int(width),
            source_nodata=src.nodata,
            source_width=src.width,
            source_height=src.height,
        )
