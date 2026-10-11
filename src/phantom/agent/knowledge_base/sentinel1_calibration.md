# Sentinel-1 calibration and acquisition metadata notes

**Scope:** working PHANTOM note. Before operational processing, pin the Sentinel-1 product specification/processor version and confirm LUT conventions in the exact SAFE product annotation.

The Sentinel-1 product contains measurement data plus annotation/calibration information that makes the raster physically interpretable. Use a validated processor or explicitly read the product's calibration LUT, noise LUT and geolocation/orbit annotations. Record whether the returned raster is detected intensity or amplitude, which calibration convention is requested (sigma-nought, beta-nought or gamma-nought), whether thermal-noise removal is applied, whether terrain correction is applied, and whether values are linear or dB.

A common calibration form for the amplitude normalisation LUT is sigma0 = |DN|² / A_sigma². This formula must be checked against the format/product-specific LUT semantics. Thermal-noise subtraction must occur in compatible linear power units. Never run Gamma/K/Weibull intensity likelihood fitting directly on a dB raster without accounting for that transformation.

Source to pin in the experiment manifest: Copernicus Data Space Sentinel-1 documentation at https://documentation.dataspace.copernicus.eu/Data/Sentinel1.html . Store product identifiers, processing baseline, acquisition time, polarisation, orbit direction, incidence-angle source, LUT references and processor version.
