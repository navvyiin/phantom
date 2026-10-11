"""Sentinel-1 SAFE annotation readers for calibration, line timing and orbit vectors.

This module intentionally parses annotation metadata rather than guessing the LUT
convention. It supports the common Sentinel-1 XML structure and fails closed when
required calibration fields are absent. Validate the exact product class and any
processor-specific noise convention against the product handbook before publication.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class CalibrationVector:
    line: int
    pixel: NDArray[np.int64]
    coefficients: dict[str, NDArray[np.float64]]


@dataclass(frozen=True)
class NoiseVector:
    line: int
    pixel: NDArray[np.int64]
    noise_power_dn: NDArray[np.float64]


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child_text(parent: ET.Element, names: set[str], *, required: bool = True) -> str | None:
    for node in parent.iter():
        if _local(node.tag) in names and node.text and node.text.strip():
            return node.text.strip()
    if required:
        raise ValueError(f"XML element is missing one of fields {sorted(names)}")
    return None


def _parse_numbers(text: str, *, dtype: type = float) -> NDArray:
    try:
        return np.asarray([dtype(token) for token in text.split()], dtype=dtype)
    except (TypeError, ValueError) as exc:
        raise ValueError("Could not parse numeric values from SAFE annotation") from exc


def _parse_utc(text: str) -> datetime:
    value = text.strip().replace("UTC=", "")
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_calibration_vectors(xml_path: str | Path) -> list[CalibrationVector]:
    """Parse line/pixel LUT vectors from a Sentinel-1 calibration annotation XML."""
    root = ET.parse(xml_path).getroot()
    vectors: list[CalibrationVector] = []
    coefficient_aliases = {
        "sigmaNought": {"sigmaNought"},
        "betaNought": {"betaNought"},
        "gamma": {"gamma", "gammaNought"},
        "dn": {"dn"},
    }
    for node in root.iter():
        if _local(node.tag) != "calibrationVector":
            continue
        line_text = _child_text(node, {"line"})
        pixel_text = _child_text(node, {"pixel"})
        pixels = _parse_numbers(pixel_text, dtype=int)
        coeffs: dict[str, NDArray[np.float64]] = {}
        for name, aliases in coefficient_aliases.items():
            text = _child_text(node, aliases, required=False)
            if text is not None:
                coeffs[name] = _parse_numbers(text, dtype=float)
        if pixels.size < 2 or np.any(np.diff(pixels) <= 0):
            raise ValueError("Calibration vector pixel knots must contain >=2 strictly increasing entries")
        if not coeffs:
            continue
        if any(v.shape != pixels.shape or np.any(~np.isfinite(v)) or np.any(v <= 0) for v in coeffs.values()):
            raise ValueError("Calibration coefficient vectors must match pixel knots and be finite/positive")
        vectors.append(CalibrationVector(int(line_text), pixels.astype(np.int64), coeffs))
    if not vectors:
        raise ValueError(f"No calibration vectors found in {xml_path}")
    vectors.sort(key=lambda row: row.line)
    if len({v.line for v in vectors}) != len(vectors):
        raise ValueError("Calibration vector line indices must be unique")
    return vectors


def parse_noise_vectors(xml_path: str | Path) -> list[NoiseVector]:
    """Parse the common range-noise vector representation from a SAFE noise XML."""
    root = ET.parse(xml_path).getroot()
    vectors: list[NoiseVector] = []
    for node in root.iter():
        tag = _local(node.tag)
        if tag not in {"noiseRangeVector", "noiseVector"}:
            continue
        line_text = _child_text(node, {"line"})
        pixel_text = _child_text(node, {"pixel"})
        noise_text = _child_text(node, {"noiseRangeLut", "noiseLut"})
        pixels = _parse_numbers(pixel_text, dtype=int)
        noise = _parse_numbers(noise_text, dtype=float)
        if pixels.size < 2 or pixels.shape != noise.shape or np.any(np.diff(pixels) <= 0):
            raise ValueError("Noise vector pixels and LUT values must match and increase strictly")
        if np.any(~np.isfinite(noise)) or np.any(noise < 0):
            raise ValueError("Noise power LUT must be finite and non-negative")
        vectors.append(NoiseVector(int(line_text), pixels.astype(np.int64), noise))
    if not vectors:
        raise ValueError(f"No supported noise vectors found in {xml_path}")
    vectors.sort(key=lambda row: row.line)
    if len({v.line for v in vectors}) != len(vectors):
        raise ValueError("Noise vector line indices must be unique")
    return vectors


def _interpolate_vectors(vectors: list[CalibrationVector] | list[NoiseVector], *, height: int, width: int,
                         coefficient: str | None = None) -> NDArray[np.float64]:
    lines = np.asarray([v.line for v in vectors], dtype=np.float64)
    if height < 1 or width < 1 or np.any(np.diff(lines) <= 0):
        raise ValueError("Invalid image shape or vector ordering")
    pixel_axis = np.arange(width, dtype=np.float64)
    knot_profiles: list[NDArray[np.float64]] = []
    for vector in vectors:
        if isinstance(vector, CalibrationVector):
            if coefficient is None or coefficient not in vector.coefficients:
                raise ValueError(f"Requested calibration coefficient {coefficient!r} is absent")
            values = vector.coefficients[coefficient]
        else:
            values = vector.noise_power_dn
        knot_profiles.append(np.interp(pixel_axis, vector.pixel, values))
    profile_matrix = np.stack(knot_profiles, axis=0)
    rows = np.arange(height, dtype=np.float64)
    # Interpolate along the azimuth-line dimension for each range sample.
    output = np.empty((height, width), dtype=np.float64)
    for col in range(width):
        output[:, col] = np.interp(rows, lines, profile_matrix[:, col])
    return output


def calibrate_measurement_array(
    samples: ArrayLike, calibration_xml: str | Path, *, coefficient: str = "sigmaNought",
    noise_xml: str | Path | None = None, clip_negative: bool = True,
) -> NDArray[np.float64]:
    """Calibrate one 2-D SAFE measurement array using its annotation LUT.

    Calibrated power = max(|sample|² - noise_power_DN, 0) / A². The selected
    calibration LUT stores the amplitude factor A. This supports real detected
    samples and complex SLC samples; the latter use squared complex magnitude.
    Noise subtraction uses the supplied product noise vectors in the matching
    raw-DN power convention before radiometric calibration.
    """
    raw = np.asarray(samples)
    if raw.ndim != 2 or np.any(~np.isfinite(raw)):
        raise ValueError("samples must be a finite 2-D real or complex array")
    vectors = parse_calibration_vectors(calibration_xml)
    calibration_lut = _interpolate_vectors(vectors, height=raw.shape[0], width=raw.shape[1], coefficient=coefficient)
    power = np.square(np.abs(raw).astype(np.float64))
    if noise_xml is not None:
        noise_vectors = parse_noise_vectors(noise_xml)
        noise_lut = _interpolate_vectors(noise_vectors, height=raw.shape[0], width=raw.shape[1])
        power = power-noise_lut
    calibrated = power/np.square(calibration_lut)
    return np.maximum(calibrated, 0.0) if clip_negative else calibrated


def parse_line_timing(annotation_xml: str | Path) -> list[tuple[int, datetime]]:
    """Read annotated line/time anchors from common Sentinel-1 XML structures.

    Supports numeric text inside a ``line``/``imageLine`` element as well as a
    nested ``lineNumber``/``imageLineNumber`` field. Only elements that also
    contain an ``azimuthTime`` are considered; arbitrary line counters elsewhere
    in the annotation are ignored.
    """
    root = ET.parse(annotation_xml).getroot()
    records: list[tuple[int, datetime]] = []
    for node in root.iter():
        if _local(node.tag) not in {"line", "imageLine"}:
            continue
        time_text = _child_text(node, {"azimuthTime"}, required=False)
        if time_text is None:
            continue
        candidate = node.text.strip() if node.text and node.text.strip() else None
        if candidate is None:
            candidate = _child_text(node, {"lineNumber", "imageLineNumber"}, required=False)
        if candidate is None:
            continue
        try:
            line_number = int(candidate)
        except ValueError as exc:
            raise ValueError(f"Invalid annotated line index: {candidate!r}") from exc
        records.append((line_number, _parse_utc(time_text)))
    records.sort(key=lambda item: item[0])
    if not records:
        raise ValueError(f"No line acquisition time records found in {annotation_xml}")
    if len({line for line, _ in records}) != len(records):
        raise ValueError("Line timing indices must be unique")
    if any(b_time <= a_time for (_, a_time), (_, b_time) in zip(records, records[1:])):
        raise ValueError("Acquisition times must increase with line index")
    return records


def interpolate_line_timestamps(records: list[tuple[int, datetime]], row_count: int) -> list[datetime]:
    """Interpolate rows from annotated times, explicitly for omitted rows only."""
    if row_count < 1 or len(records) < 2:
        raise ValueError("row_count >=1 and at least two timing anchors are required")
    anchors = sorted((int(line), _parse_utc(timestamp.isoformat())) for line, timestamp in records)
    lines = np.asarray([item[0] for item in anchors], dtype=float)
    seconds = np.asarray([item[1].timestamp() for item in anchors], dtype=float)
    if np.any(np.diff(lines) <= 0) or np.any(np.diff(seconds) <= 0):
        raise ValueError("Line indices and acquisition times must increase strictly")
    target = np.arange(row_count, dtype=float)
    interpolated = np.interp(target, lines, seconds)
    return [datetime.fromtimestamp(float(value), tz=timezone.utc) for value in interpolated]


def parse_precise_orbit_vectors(orbit_xml: str | Path) -> list[dict[str, object]]:
    """Read UTC and XYZ/VXYZ state vectors from a Sentinel-1 precise orbit XML."""
    root = ET.parse(orbit_xml).getroot()
    result: list[dict[str, object]] = []
    for node in root.iter():
        if _local(node.tag) != "OSV":
            continue
        fields = {_local(child.tag): child.text.strip() for child in node if child.text and child.text.strip()}
        if not {"UTC", "X", "Y", "Z", "VX", "VY", "VZ"}.issubset(fields):
            continue
        result.append({
            "time_utc": _parse_utc(fields["UTC"]),
            "position_ecef_m": np.asarray([float(fields[k]) for k in ("X", "Y", "Z")], dtype=float),
            "velocity_ecef_m_s": np.asarray([float(fields[k]) for k in ("VX", "VY", "VZ")], dtype=float),
        })
    result.sort(key=lambda item: item["time_utc"])
    if not result:
        raise ValueError(f"No precise orbit OSV vectors found in {orbit_xml}")
    return result
