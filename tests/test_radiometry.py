import numpy as np
import pytest

from phantom.physics.radiometry import sigma0_db_to_linear


def test_sigma0_db_to_linear_known_values():
    result = sigma0_db_to_linear(np.array([-20.0, -10.0, 0.0, 10.0]))

    np.testing.assert_allclose(
        result.data,
        [0.01, 0.1, 1.0, 10.0],
        rtol=1e-12,
    )
    assert not np.any(np.ma.getmaskarray(result))


def test_nodata_is_masked_before_conversion():
    values = np.array([-10.0, -32768.0, 0.0], dtype=np.float64)

    result = sigma0_db_to_linear(values, nodata=-32768.0)

    np.testing.assert_allclose(result.data[[0, 2]], [0.1, 1.0])
    np.testing.assert_array_equal(
        np.ma.getmaskarray(result),
        [False, True, False],
    )


def test_existing_mask_is_preserved():
    values = np.ma.array(
        [-10.0, 9999.0, 0.0],
        mask=[False, True, False],
    )

    result = sigma0_db_to_linear(values)

    np.testing.assert_allclose(result.data[[0, 2]], [0.1, 1.0])
    np.testing.assert_array_equal(
        np.ma.getmaskarray(result),
        [False, True, False],
    )


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_unmasked_nonfinite_input_is_rejected(value):
    with pytest.raises(ValueError, match="must be finite"):
        sigma0_db_to_linear(np.array([0.0, value]))


def test_overflow_is_rejected():
    with pytest.raises(ValueError, match="overflowed"):
        sigma0_db_to_linear(np.array([4000.0]))


def test_underflow_is_rejected():
    with pytest.raises(ValueError, match="underflowed"):
        sigma0_db_to_linear(np.array([-4000.0]))


def test_nan_nodata_is_masked():
    values = np.array([-10.0, np.nan, 0.0])

    result = sigma0_db_to_linear(values, nodata=np.nan)

    np.testing.assert_array_equal(
        np.ma.getmaskarray(result),
        [False, True, False],
    )
    np.testing.assert_allclose(result.data[[0, 2]], [0.1, 1.0])


def test_nonfinite_nodata_sentinel_is_rejected():
    with pytest.raises(ValueError, match="nodata must be finite or NaN"):
        sigma0_db_to_linear(np.array([0.0]), nodata=np.inf)
