"""Validate xView3 annotation coordinates against a scene raster."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import rasterio

from phantom.data.annotation_validation import validate_annotation_coordinates


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--annotations-csv", type=Path, required=True)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    scene_dir = args.scene_dir.resolve()
    csv_path = args.annotations_csv.resolve()
    raster_path = scene_dir / "VV_dB.tif"
    output_path = args.output.resolve()

    for path in (csv_path, raster_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required input does not exist: {path}")

    selected: list[dict[str, str]] = []
    selected_csv_lines: list[int] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "scene_id",
            "detect_lon",
            "detect_lat",
            "detect_scene_row",
            "detect_scene_column",
            "source",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Annotation CSV is missing columns: {sorted(missing)}")

        for line_number, row in enumerate(reader, start=2):
            if row["scene_id"].strip() == args.scene_id:
                selected.append(row)
                selected_csv_lines.append(line_number)

    if not selected:
        raise ValueError(f"No annotations found for scene_id={args.scene_id!r}")

    def numeric(field: str, *, integer: bool = False) -> list[float] | list[int]:
        values = []
        for line_number, row in enumerate(selected, start=2):
            raw = row[field].strip()
            try:
                value = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid {field} value for scene {args.scene_id} "
                    f"at selected-record index {line_number - 1}: {raw!r}"
                ) from exc
            if integer:
                if not value.is_integer():
                    raise ValueError(f"{field} must be integer-valued; got {raw!r}")
                values.append(int(value))
            else:
                values.append(value)
        return values

    with rasterio.open(raster_path) as raster:
        if raster.crs is None:
            raise ValueError(f"Raster has no CRS: {raster_path}")

        longitudes = numeric("detect_lon")
        latitudes = numeric("detect_lat")
        recorded_rows = numeric("detect_scene_row", integer=True)
        recorded_columns = numeric("detect_scene_column", integer=True)

        validation = validate_annotation_coordinates(
            longitudes,
            latitudes,
            recorded_rows,
            recorded_columns,
            raster_crs=raster.crs,
            raster_transform=raster.transform,
            raster_width=raster.width,
            raster_height=raster.height,
            tolerance_pixels=2.0,
        )

        from rasterio.warp import transform as transform_coordinates

        xs, ys = transform_coordinates(
            "EPSG:4326", raster.crs, longitudes, latitudes
        )
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)
        fractional_columns = (
            (xs - raster.transform.c) / raster.transform.a
        )
        fractional_rows = (
            (ys - raster.transform.f) / raster.transform.e
        )
        predicted_rows = np.floor(fractional_rows + 0.5).astype(int)
        predicted_columns = np.floor(fractional_columns + 0.5).astype(int)

        mismatches = []
        for i, (recorded_row, recorded_column, predicted_row, predicted_column) in enumerate(
            zip(recorded_rows, recorded_columns, predicted_rows, predicted_columns, strict=True)
        ):
            row_error = recorded_row - predicted_row
            column_error = recorded_column - predicted_column
            if row_error != 0 or column_error != 0:
                mismatches.append({
                    "csv_line": selected_csv_lines[i],
                    "source": selected[i]["source"].strip(),
                    "longitude": longitudes[i],
                    "latitude": latitudes[i],
                    "recorded_row": int(recorded_row),
                    "predicted_row": int(predicted_row),
                    "row_error_recorded_minus_predicted": int(row_error),
                    "recorded_column": int(recorded_column),
                    "predicted_column": int(predicted_column),
                    "column_error_recorded_minus_predicted": int(column_error),
                    "fractional_row": float(fractional_rows[i]),
                    "fractional_column": float(fractional_columns[i]),
                })

        raster_metadata = {
            "path": str(raster_path),
            "width": raster.width,
            "height": raster.height,
            "crs": raster.crs.to_string(),
            "transform": list(raster.transform)[:6],
            "bounds": list(raster.bounds),
            "pixel_size": [raster.transform.a, raster.transform.e],
            "dtype": list(raster.dtypes),
            "nodata": raster.nodata,
            "file_size_bytes": raster_path.stat().st_size,
        }

    report = {
        "report_schema_version": "1.0",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "validation_type": "annotation_geolocation_consistency",
        "interpretation_limit": (
            "Coordinate consistency only. This report does not validate vessel "
            "labels, detector performance, AIS association, or illicit activity."
        ),
        "scene_id": args.scene_id,
        "inputs": {
            "annotations_csv": str(csv_path),
            "annotations_csv_sha256": sha256_file(csv_path),
            "raster": raster_metadata,
        },
        "annotation_sources": dict(
            sorted(Counter(row["source"].strip() for row in selected).items())
        ),
        "coordinate_validation": {
            **validation,
            "nearest_pixel_mismatches": mismatches,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(json.dumps({
        "report": str(output_path),
        "scene_id": args.scene_id,
        "annotation_count": validation["annotation_count"],
        "within_tolerance_both_axes": validation["within_tolerance_both_axes"],
        "predicted_pixels_in_bounds": validation["predicted_pixels_in_bounds"],
        "row_residual": validation["row_residual_recorded_minus_predicted"],
        "column_residual": validation["column_residual_recorded_minus_predicted"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
