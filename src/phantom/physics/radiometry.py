"""Explicit radiometric conversions for already-calibrated SAR data."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def sigma0_db_to_linear(
    values_db: ArrayLike,
    *,
    nodata: float | None = None,
) -> np.ma.MaskedArray:
    """Convert Sigma0 expressed in dB to dimensionless linear power.

    The conversion is sigma0_linear = 10 ** (sigma0_db / 10).
    This function expects already-calibrated Sigma0 in dB; it does not
    calibrate raw Sentinel-1 digital numbers or convert log-amplitude data.

    Existing masked-array masks and an optional NoData sentinel are preserved.
    Unmasked non-finite inputs, overflow and numerical underflow are rejected.
    """
    source = np.ma.asarray(values_db)
    data = np.asarray(source.data, dtype=np.float64)
    mask = np.ma.getmaskarray(source).copy()

    if nodata is not None:
        nodata_value = float(nodata)
        if np.isnan(nodata_value):
            mask |= np.isnan(data)
        elif np.isfinite(nodata_value):
            mask |= data == nodata_value
        else:
            raise ValueError("nodata must be finite or NaN")

    if np.any(~np.isfinite(data) & ~mask):
        raise ValueError("Unmasked dB inputs must be finite")

    linear = np.zeros(data.shape, dtype=np.float64)
    valid = ~mask

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        converted = np.power(10.0, data[valid] / 10.0)

    if np.any(~np.isfinite(converted)):
        raise ValueError("Sigma0 dB conversion overflowed")

    if np.any(converted == 0.0):
        raise ValueError("Sigma0 dB conversion underflowed to zero")

    linear[valid] = converted
    return np.ma.array(linear, mask=mask, copy=False)
