from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from phantom.physics.radar import doppler_centroid_hz
from phantom.physics.sentinel1_safe import (
    calibrate_measurement_array,
    interpolate_line_timestamps,
    parse_calibration_vectors,
    parse_noise_vectors,
    parse_precise_orbit_vectors,
)


def test_safe_calibration_xml_lut_interpolation_and_noise_subtraction(tmp_path: Path):
    cal = tmp_path / "calibration.xml"
    cal.write_text("""<root><calibrationVectorList>
      <calibrationVector><line>0</line><pixel>0 3</pixel><sigmaNought>2 2</sigmaNought><betaNought>1 1</betaNought></calibrationVector>
      <calibrationVector><line>2</line><pixel>0 3</pixel><sigmaNought>2 2</sigmaNought><betaNought>1 1</betaNought></calibrationVector>
    </calibrationVectorList></root>""", encoding="utf-8")
    noise = tmp_path / "noise.xml"
    noise.write_text("""<root><noiseRangeVectorList>
      <noiseRangeVector><line>0</line><pixel>0 3</pixel><noiseRangeLut>1 1</noiseRangeLut></noiseRangeVector>
      <noiseRangeVector><line>2</line><pixel>0 3</pixel><noiseRangeLut>1 1</noiseRangeLut></noiseRangeVector>
    </noiseRangeVectorList></root>""", encoding="utf-8")
    assert len(parse_calibration_vectors(cal)) == 2
    assert len(parse_noise_vectors(noise)) == 2
    samples = np.full((3, 4), 3.0)
    calibrated = calibrate_measurement_array(samples, cal, coefficient="sigmaNought", noise_xml=noise)
    np.testing.assert_allclose(calibrated, 2.0)  # (3² - 1)/2²


def test_safe_complex_samples_and_missing_coefficients_fail_closed(tmp_path: Path):
    cal = tmp_path / "calibration.xml"
    cal.write_text("""<root><calibrationVector><line>0</line><pixel>0 2</pixel><sigmaNought>2 2</sigmaNought></calibrationVector>
      <calibrationVector><line>2</line><pixel>0 2</pixel><sigmaNought>2 2</sigmaNought></calibrationVector></root>""", encoding="utf-8")
    samples = np.full((2, 3), 3+4j)
    out = calibrate_measurement_array(samples, cal)
    np.testing.assert_allclose(out, 6.25)  # |3+4j|²/2²
    with pytest.raises(ValueError, match="absent"):
        calibrate_measurement_array(samples, cal, coefficient="gamma")


def test_precise_orbit_vector_xml_reader(tmp_path: Path):
    path = tmp_path / "orbit.xml"
    path.write_text("""<Earth_Explorer_File><Data_Block><List_of_OSVs><OSV>
      <UTC>UTC=2026-01-01T00:00:00</UTC><X>1</X><Y>2</Y><Z>3</Z><VX>4</VX><VY>5</VY><VZ>6</VZ>
    </OSV></List_of_OSVs></Data_Block></Earth_Explorer_File>""", encoding="utf-8")
    rows = parse_precise_orbit_vectors(path)
    assert rows[0]["time_utc"] == datetime(2026, 1, 1, tzinfo=timezone.utc)
    np.testing.assert_allclose(rows[0]["position_ecef_m"], [1, 2, 3])
    np.testing.assert_allclose(rows[0]["velocity_ecef_m_s"], [4, 5, 6])


def test_line_timing_interpolation():
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    t1 = datetime(2026, 1, 1, 0, 0, 2, tzinfo=timezone.utc)
    times = interpolate_line_timestamps([(0, t0), (2, t1)], 3)
    assert times[1] == datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc)


def test_geometric_doppler_centroid_sign_and_scale():
    assert doppler_centroid_hz([10, 0, 0], [1, 0, 0], 0.05) == pytest.approx(-400)
    assert doppler_centroid_hz([-10, 0, 0], [1, 0, 0], 0.05) == pytest.approx(400)


def test_line_timing_reader_supports_nested_sentinel_structure(tmp_path: Path):
    from phantom.physics.sentinel1_safe import parse_line_timing

    path = tmp_path / "annotation.xml"
    path.write_text(
        """<root><lineList><line><lineNumber>0</lineNumber><azimuthTime>2026-01-01T00:00:00Z</azimuthTime></line>
        <line><lineNumber>10</lineNumber><azimuthTime>2026-01-01T00:00:01Z</azimuthTime></line></lineList></root>""",
        encoding="utf-8",
    )
    records = parse_line_timing(path)
    assert [line for line, _ in records] == [0, 10]
    assert (records[1][1] - records[0][1]).total_seconds() == pytest.approx(1.0)
