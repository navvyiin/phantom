import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from phantom.data.raster_tiling import iter_sigma0_db_tiles


def _write_raster(path, values):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=values.shape[1],
        height=values.shape[0],
        count=1,
        dtype="float32",
        crs="EPSG:32631",
        transform=from_origin(500000, 6000000, 10, 10),
        nodata=-32768.0,
    ) as dst:
        dst.write(values.astype(np.float32), 1)


def test_tiles_cover_raster_and_have_deterministic_ids(tmp_path):
    path = tmp_path / "scene.tif"
    _write_raster(path, np.arange(35, dtype=float).reshape(5, 7) - 20)

    tiles = list(
        iter_sigma0_db_tiles(
            path, tile_size=4, overlap=1, prefix="scene"
        )
    )

    assert len(tiles) == 4
    assert [tile.tile_id for tile in tiles] == [
        "scene_000000",
        "scene_000001",
        "scene_000002",
        "scene_000003",
    ]
    assert [(tile.row_off, tile.col_off) for tile in tiles] == [
        (0, 0), (0, 3), (1, 0), (1, 3)
    ]

    coverage = np.zeros((5, 7), dtype=bool)
    for tile in tiles:
        coverage[
            tile.row_off:tile.row_off + tile.height,
            tile.col_off:tile.col_off + tile.width,
        ] = True
    assert coverage.all()


def test_tiles_preserve_masks_and_window_transforms(tmp_path):
    path = tmp_path / "scene.tif"
    values = np.full((4, 4), -10.0)
    values[1, 2] = -32768.0
    _write_raster(path, values)

    tiles = list(iter_sigma0_db_tiles(path, tile_size=3, overlap=1))
    tile = next(t for t in tiles if (t.row_off, t.col_off) == (0, 1))

    assert tile.sigma0_linear.shape == (3, 3)
    assert np.ma.getmaskarray(tile.sigma0_linear)[1, 1]
    assert tile.crs.to_epsg() == 32631
    assert tile.transform == from_origin(500010, 6000000, 10, 10)
    assert tile.source_width == 4
    assert tile.source_height == 4
    assert np.all(tile.sigma0_linear.data[~np.ma.getmaskarray(tile.sigma0_linear)] > 0)


def test_small_raster_yields_one_edge_tile(tmp_path):
    path = tmp_path / "small.tif"
    _write_raster(path, np.full((2, 3), -10.0))

    tiles = list(iter_sigma0_db_tiles(path, tile_size=8, overlap=2))

    assert len(tiles) == 1
    assert tiles[0].sigma0_linear.shape == (2, 3)
    assert (tiles[0].row_off, tiles[0].col_off) == (0, 0)


@pytest.mark.parametrize(
    ("tile_size", "overlap", "message"),
    [
        (0, 0, "tile_size must be positive"),
        (4, 4, "overlap must satisfy"),
        (4, -1, "overlap must satisfy"),
        (2.5, 0, "tile_size must be an integer"),
    ],
)
def test_invalid_tiling_parameters_are_rejected(
    tmp_path, tile_size, overlap, message
):
    path = tmp_path / "scene.tif"
    _write_raster(path, np.full((3, 3), -10.0))

    with pytest.raises(ValueError, match=message):
        list(
            iter_sigma0_db_tiles(
                path, tile_size=tile_size, overlap=overlap
            )
        )
