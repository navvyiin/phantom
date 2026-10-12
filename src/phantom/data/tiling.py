"""Overlap-aware array/raster tiling and optional COG/Zarr I/O."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class Tile:
    data: NDArray
    row_off: int
    col_off: int
    height: int
    width: int
    tile_id: str


def iter_array_tiles(array: ArrayLike, *, tile_size: int = 1024, overlap: int = 128, prefix: str = "tile") -> Iterator[Tile]:
    """Yield tiles from HW or CHW arrays, including smaller right/bottom edge tiles."""
    arr = np.asarray(array)
    if arr.ndim not in {2,3} or tile_size < 1 or overlap < 0 or overlap >= tile_size:
        raise ValueError("array must be HW/CHW and 0 <= overlap < tile_size")
    h, w = arr.shape[-2:]; stride = tile_size-overlap
    row_starts = list(range(0, max(h-tile_size,0)+1, stride))
    col_starts = list(range(0, max(w-tile_size,0)+1, stride))
    if not row_starts or row_starts[-1] != max(0,h-tile_size): row_starts.append(max(0,h-tile_size))
    if not col_starts or col_starts[-1] != max(0,w-tile_size): col_starts.append(max(0,w-tile_size))
    seen: set[tuple[int,int]] = set(); idx = 0
    for r in sorted(set(row_starts)):
        for c in sorted(set(col_starts)):
            if (r,c) in seen: continue
            seen.add((r,c)); data = arr[..., r:min(r+tile_size,h), c:min(c+tile_size,w)]
            yield Tile(data=data, row_off=r, col_off=c, height=data.shape[-2], width=data.shape[-1], tile_id=f"{prefix}_{idx:06d}")
            idx += 1


def read_raster(path: str | Path, *, bands: list[int] | None = None) -> tuple[np.ndarray, dict[str, object]]:
    try:
        import rasterio
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Raster I/O requires the geo extra") from exc
    with rasterio.open(path) as src:
        indexes = bands or list(range(1, src.count+1))
        array = src.read(indexes)
        meta = {"transform": tuple(src.transform), "crs": str(src.crs), "width": src.width, "height": src.height, "count": len(indexes), "nodata": src.nodata, "dtype": str(src.dtypes[indexes[0]-1])}
    return array, meta


def write_cog(path: str | Path, array: ArrayLike, *, crs: str, transform: object, nodata: float | None = None) -> None:
    try:
        import rasterio
        from rasterio.shutil import copy as rio_copy
    except ImportError as exc:  # pragma: no cover
        raise ImportError("COG writing requires the geo extra") from exc
    arr = np.asarray(array)
    if arr.ndim == 2: arr = arr[None, ...]
    if arr.ndim != 3: raise ValueError("array must be HW or CHW")
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    source = path.with_suffix(".intermediate.tif")
    with rasterio.open(source, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0], dtype=arr.dtype, crs=crs, transform=transform, nodata=nodata, tiled=True, compress="deflate") as dst:
        dst.write(arr)
    rio_copy(source, path, driver="COG", compress="DEFLATE", overview_resampling="average")
    source.unlink(missing_ok=True)


def write_zarr(path: str | Path, array: ArrayLike, *, chunks: tuple[int, ...] | None = None) -> None:
    try:
        import zarr
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Zarr writing requires the geo extra") from exc
    arr = np.asarray(array); path = Path(path)
    if path.exists(): raise FileExistsError(f"Refusing to overwrite immutable Zarr output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    zarr.save_array(str(path), arr, chunks=chunks, overwrite=False)
