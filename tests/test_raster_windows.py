import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from phantom.data.raster_windows import read_sigma0_db_window


def _write_test_raster(path):
    values = np.array(
        [
            [-20.0, -10.0, 0.0, 10.0],
            [-15.0, -32768.0, -5.0, 5.0],
            [-30.0, -25.0, -12.0, -2.0],
        ],
        dtype=np.float32,
    )
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=4,
        height=3,
        count=1,
        dtype="float32",
        crs="EPSG:32631",
        transform=from_origin(500000, 6000000, 10, 10),
        nodata=-32768.0,
    ) as dst:
        dst.write(values, 1)
    return values


def test_reads_window_converts_power_and_preserves_metadata(tmp_path):
    path = tmp_path / "sigma0_db.tif"
    _write_test_raster(path)

    result = read_sigma0_db_window(
        path, row_off=0, col_off=1, height=2, width=2
    )

    assert result.sigma0_linear.shape == (2, 2)
    np.testing.assert_allclose(
        result.sigma0_linear.data[0],
        [0.1, 1.0],
    )
    np.testing.assert_array_equal(
        np.ma.getmaskarray(result.sigma0_linear),
        [[False, False], [True, False]],
    )
    assert result.crs.to_epsg() == 32631
    assert result.transform == from_origin(500010, 6000000, 10, 10)
    assert (result.row_off, result.col_off) == (0, 1)
    assert (result.height, result.width) == (2, 2)
    assert (result.source_width, result.source_height) == (4, 3)
    assert result.source_nodata == -32768.0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"row_off": -1, "col_off": 0, "height": 1, "width": 1},
         "offsets must be non-negative"),
        ({"row_off": 0, "col_off": 0, "height": 0, "width": 1},
         "height and width must be positive"),
        ({"row_off": 0, "col_off": 0, "height": 1, "width": 5},
         "extends beyond raster bounds"),
        ({"row_off": 0.5, "col_off": 0, "height": 1, "width": 1},
         "row_off must be an integer"),
    ],
)
def test_rejects_invalid_windows(tmp_path, kwargs, message):
    path = tmp_path / "sigma0_db.tif"
    _write_test_raster(path)

    with pytest.raises(ValueError, match=message):
        read_sigma0_db_window(path, **kwargs)


def test_reads_only_requested_window(tmp_path):
    path = tmp_path / "sigma0_db.tif"
    _write_test_raster(path)

    result = read_sigma0_db_window(
        path, row_off=1, col_off=2, height=1, width=2
    )

    assert result.sigma0_linear.shape == (1, 2)
    np.testing.assert_allclose(result.sigma0_linear.data, [[10 ** -0.5, 10 ** 0.5]])
