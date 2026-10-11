"""Synthetic aperture-synthesis experiments: SAR PSF, dirty beam, matched filter and CLEAN."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import fftconvolve

FloatArray = NDArray[np.float64]


def simulate_sar_psf(size: int = 129, range_width_px: float = 2.0, azimuth_width_px: float = 3.0, sidelobe_floor: float = 0.0) -> FloatArray:
    """Idealised separable squared-sinc intensity PSF with configurable widths."""
    if size < 9 or range_width_px <= 0 or azimuth_width_px <= 0 or not 0 <= sidelobe_floor < 1:
        raise ValueError("Invalid PSF parameters")
    axis = np.arange(size, dtype=np.float64) - (size - 1) / 2
    r = np.sinc(axis / range_width_px) ** 2
    a = np.sinc(axis / azimuth_width_px) ** 2
    psf = np.outer(a, r)
    return np.maximum(psf, sidelobe_floor * psf.max()) / psf.max()


def simulate_dirty_beam(uv_sampling: ArrayLike, output_shape: tuple[int, int] | None = None) -> FloatArray:
    """Form a radio-interferometer dirty beam as inverse FFT of a sampled uv plane."""
    uv = np.asarray(uv_sampling, dtype=np.complex128)
    if uv.ndim != 2 or not np.all(np.isfinite(uv)):
        raise ValueError("uv_sampling must be a finite 2-D array")
    beam = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(uv))).real
    if output_shape is not None and beam.shape != output_shape:
        # Interpolate-free centre crop/pad keeps the experiment deterministic.
        out = np.zeros(output_shape, dtype=np.float64)
        h, w = min(out.shape[0], beam.shape[0]), min(out.shape[1], beam.shape[1])
        y0, x0 = (beam.shape[0]-h)//2, (beam.shape[1]-w)//2
        oy, ox = (out.shape[0]-h)//2, (out.shape[1]-w)//2
        out[oy:oy+h, ox:ox+w] = beam[y0:y0+h, x0:x0+w]
        beam = out
    peak = np.max(np.abs(beam))
    return beam / peak if peak > 0 else beam


def matched_filter(image: ArrayLike, point_spread_function: ArrayLike) -> FloatArray:
    """Correlate an image with the conjugate-reversed template."""
    x = np.asarray(image, dtype=np.float64)
    psf = np.asarray(point_spread_function, dtype=np.float64)
    if x.ndim != 2 or psf.ndim != 2 or min(psf.shape) < 1:
        raise ValueError("Image and PSF must be 2-D arrays")
    kernel = np.flip(psf)
    norm = np.sum(kernel * kernel)
    if norm <= 0:
        raise ValueError("PSF must have non-zero energy")
    return fftconvolve(x, kernel, mode="same") / np.sqrt(norm)


@dataclass(frozen=True)
class CleanResult:
    components: FloatArray
    residual: FloatArray
    iterations: int


def clean_deconvolution(dirty_image: ArrayLike, psf: ArrayLike, *, gain: float = 0.1, threshold: float = 0.03, max_iterations: int = 100) -> CleanResult:
    """Högbom CLEAN-style loop with a fixed PSF; pedagogical, not operational SAR processing."""
    dirty = np.asarray(dirty_image, dtype=np.float64)
    beam = np.asarray(psf, dtype=np.float64)
    if dirty.ndim != 2 or beam.ndim != 2 or not 0 < gain <= 1 or threshold < 0 or max_iterations < 1:
        raise ValueError("Invalid CLEAN inputs")
    if not np.isfinite(dirty).all() or not np.isfinite(beam).all():
        raise ValueError("Inputs must be finite")
    peak = np.unravel_index(np.argmax(np.abs(beam)), beam.shape)
    beam = beam / beam[peak]
    residual = dirty.copy()
    components = np.zeros_like(dirty)
    cy, cx = peak
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        y, x = np.unravel_index(np.argmax(np.abs(residual)), residual.shape)
        amp = residual[y, x]
        if abs(amp) <= threshold:
            iterations -= 1
            break
        comp = gain * amp
        components[y, x] += comp
        # Place the PSF peak at the chosen residual pixel, clipping at image borders.
        shifted = np.zeros_like(residual)
        dst_y0, dst_y1 = max(0, y-cy), min(residual.shape[0], y + (beam.shape[0]-cy))
        dst_x0, dst_x1 = max(0, x-cx), min(residual.shape[1], x + (beam.shape[1]-cx))
        src_y0, src_y1 = dst_y0-y+cy, dst_y1-y+cy
        src_x0, src_x1 = dst_x0-x+cx, dst_x1-x+cx
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = beam[src_y0:src_y1, src_x0:src_x1]
        residual -= comp * shifted
    return CleanResult(components=components, residual=residual, iterations=iterations)


def peak_sidelobe_level_db(psf: ArrayLike, exclusion_radius_px: int = 4) -> float:
    arr = np.asarray(psf, dtype=np.float64)
    if arr.ndim != 2 or exclusion_radius_px < 1:
        raise ValueError("PSF must be 2-D and exclusion radius >=1")
    y0, x0 = np.unravel_index(np.argmax(np.abs(arr)), arr.shape)
    yy, xx = np.ogrid[:arr.shape[0], :arr.shape[1]]
    sidelobes = np.abs(arr)[(yy-y0)**2 + (xx-x0)**2 > exclusion_radius_px**2]
    peak = np.max(np.abs(arr))
    side_peak = float(np.max(sidelobes)) if sidelobes.size else 0.0
    return float(20*np.log10(max(side_peak, np.finfo(float).tiny) / peak))
