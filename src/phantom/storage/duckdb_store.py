"""DuckDB storage/query adapter with immutable scene lineage and agent-run audit logs."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


class DuckDBStore:
    """A small local analytical store; use PostGIS for concurrent production services."""

    def __init__(self, database_path: str | Path = "data/phantom.duckdb") -> None:
        try:
            import duckdb
        except ImportError as exc:  # pragma: no cover
            raise ImportError("DuckDB store requires the geo extra") from exc
        self._duckdb = duckdb
        self.database_path = str(database_path)
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = duckdb.connect(self.database_path)
        self.connection.execute(SCHEMA_PATH.read_text(encoding="utf-8"))

    def close(self) -> None:
        self.connection.close()

    @staticmethod
    def _json_value(value: Any) -> str | None:
        if value is None:
            return None
        return json.dumps(value, default=str, sort_keys=True)

    def insert_scene(self, record: dict[str, Any]) -> None:
        """Insert a scene manifest. Existing scene IDs must have identical lineage."""
        required = {
            "scene_id", "acquired_at", "source_uri", "source_sha256",
            "processing_version", "config_hash",
        }
        missing = required - record.keys()
        if missing:
            raise ValueError(f"Scene record missing {sorted(missing)}")
        scene_id = str(record["scene_id"])
        existing = self.connection.execute(
            "SELECT source_sha256, processing_version, config_hash FROM scenes WHERE scene_id = ?",
            [scene_id],
        ).fetchone()
        lineage = (str(record["source_sha256"]), str(record["processing_version"]), str(record["config_hash"]))
        if existing is not None:
            if tuple(existing) != lineage:
                raise ValueError(f"Scene {scene_id} already exists with different immutable lineage")
            return  # exact idempotent replay
        self.connection.execute(
            """INSERT INTO scenes
            (scene_id, acquired_at, source_uri, source_sha256, processing_version,
             config_hash, region, sea_state, manifest_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                scene_id, record["acquired_at"], record["source_uri"], record["source_sha256"],
                record["processing_version"], record["config_hash"], record.get("region"),
                record.get("sea_state"), self._json_value(record.get("manifest_json")),
            ],
        )

    def insert_detections(self, records: list[dict[str, Any]]) -> None:
        """Insert or replace detections by stable ID after validating record shape."""
        if not records:
            return
        required = {
            "detection_id", "scene_id", "acquired_at", "lon", "lat", "score_raw",
            "model_version", "processing_run_id",
        }
        for i, row in enumerate(records):
            missing = required - row.keys()
            if missing:
                raise ValueError(f"Detection record {i} missing {sorted(missing)}")
        cols = list(records[0].keys())
        if any(set(r.keys()) != set(cols) for r in records):
            raise ValueError("All detection records in a batch must have identical keys")
        names = ",".join('"' + c + '"' for c in cols)
        placeholders = ",".join("?" for _ in cols)
        values = []
        for row in records:
            converted = []
            for key in cols:
                value = row[key]
                if key.endswith("_json") and value is not None and not isinstance(value, str):
                    value = self._json_value(value)
                converted.append(value)
            values.append(tuple(converted))
        self.connection.executemany(
            f"INSERT OR REPLACE INTO detections ({names}) VALUES ({placeholders})", values
        )

    def insert_ais_messages(self, records: list[dict[str, Any]]) -> None:
        """Idempotently insert AIS positions using the (track_id, timestamp) key."""
        if not records:
            return
        columns = [
            "track_id", "timestamp", "lon", "lat", "sog_knots", "cog_degrees",
            "message_source", "reception_region", "position_covariance_json",
        ]
        values: list[tuple[Any, ...]] = []
        for index, record in enumerate(records):
            if not {"track_id", "timestamp", "lon", "lat"}.issubset(record):
                raise ValueError(f"AIS record {index} requires track_id, timestamp, lon and lat")
            values.append(tuple(
                self._json_value(record.get(name)) if name == "position_covariance_json" and record.get(name) is not None
                and not isinstance(record.get(name), str) else record.get(name)
                for name in columns
            ))
        placeholders = ",".join("?" for _ in columns)
        self.connection.executemany(
            f"INSERT OR REPLACE INTO ais_tracks ({','.join(columns)}) VALUES ({placeholders})", values
        )

    def query_detections(
        self, *, min_lon: float, min_lat: float, max_lon: float, max_lat: float,
        start_time: str | None = None, end_time: str | None = None,
        min_length_m: float | None = None, max_length_m: float | None = None,
        min_score: float = 0.0, limit: int = 1000, scene_id: str | None = None,
        sort_by: str = "acquired_at", descending: bool = True,
    ) -> list[dict[str, Any]]:
        if not (-180 <= min_lon <= max_lon <= 180 and -90 <= min_lat <= max_lat <= 90):
            raise ValueError("Invalid lon/lat bounding box")
        if limit < 1:
            raise ValueError("limit must be positive")
        if min_length_m is not None and max_length_m is not None and min_length_m > max_length_m:
            raise ValueError("min_length_m must not exceed max_length_m")
        order_columns = {"acquired_at": "acquired_at", "score": "COALESCE(score_calibrated, score_raw)", "length": "length_m"}
        if sort_by not in order_columns:
            raise ValueError("sort_by must be one of acquired_at, score or length")
        query = (
            "SELECT * FROM detections WHERE lon BETWEEN ? AND ? AND lat BETWEEN ? AND ? "
            "AND COALESCE(score_calibrated, score_raw) >= ?"
        )
        params: list[Any] = [min_lon, max_lon, min_lat, max_lat, min_score]
        if scene_id is not None:
            query += " AND scene_id = ?"
            params.append(scene_id)
        if start_time:
            query += " AND acquired_at >= ?"
            params.append(start_time)
        if end_time:
            query += " AND acquired_at <= ?"
            params.append(end_time)
        if min_length_m is not None:
            query += " AND length_m >= ?"
            params.append(min_length_m)
        if max_length_m is not None:
            query += " AND length_m <= ?"
            params.append(max_length_m)
        query += f" ORDER BY {order_columns[sort_by]} {'DESC' if descending else 'ASC'} NULLS LAST LIMIT ?"
        params.append(limit)
        result = self.connection.execute(query, params).fetchdf()
        return result.to_dict(orient="records")

    def summary_for_scene(self, scene_id: str) -> dict[str, Any]:
        row = self.connection.execute(
            "SELECT COUNT(*) n, AVG(dark_posterior) mean_dark_posterior, "
            "SUM(CASE WHEN ais_match THEN 1 ELSE 0 END) matched "
            "FROM detections WHERE scene_id = ?", [scene_id],
        ).fetchone()
        return {
            "scene_id": scene_id,
            "detection_count": int(row[0]),
            "mean_dark_posterior": None if row[1] is None else float(row[1]),
            "ais_matched_count": int(row[2] or 0),
        }

    def log_agent_run(
        self, *, run_id: str, question: str, result: dict[str, Any], latency_ms: float,
        cost_usd: float | None = None, model_name: str | None = None,
        prompt_version: str | None = None, error: str | None = None,
    ) -> None:
        """Persist trace metadata without credentials; safe for API instrumentation."""
        if not run_id or not question.strip() or latency_ms < 0:
            raise ValueError("run_id, non-empty question and non-negative latency are required")
        sensitive_names = {"api_key", "authorization", "token", "password", "secret", "credential", "access_token", "refresh_token"}
        def redact(value: Any) -> Any:
            if isinstance(value, dict):
                return {k: ("[REDACTED]" if str(k).lower() in sensitive_names else redact(v)) for k, v in value.items()}
            if isinstance(value, list):
                return [redact(v) for v in value]
            return value
        safe_trace = redact(result.get("tool_trace", []))
        claims = result.get("numeric_claims", [])
        self.connection.execute(
            """INSERT OR REPLACE INTO agent_runs
            (run_id, created_at, question, answer, tool_trace_json, numeric_claims_json,
             latency_ms, cost_usd, model_name, prompt_version, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                run_id, datetime.now(timezone.utc), question, result.get("answer"),
                self._json_value(safe_trace), self._json_value(claims), float(latency_ms),
                cost_usd if cost_usd is not None else result.get("cost_usd"),
                model_name or result.get("model_name"),
                prompt_version or result.get("prompt_version"), error,
            ],
        )


def write_geoparquet(
    records: list[dict[str, Any]], output_path: str | Path, *,
    lon_key: str = "lon", lat_key: str = "lat", crs: str = "EPSG:4326",
) -> None:
    """Write point records as GeoParquet; requires geopandas/shapely/pyarrow."""
    try:
        import geopandas as gpd
        from shapely.geometry import Point
    except ImportError as exc:  # pragma: no cover
        raise ImportError("GeoParquet writing requires the geo extra") from exc
    if not records:
        raise ValueError("Cannot write empty GeoParquet without a schema")
    frame = gpd.GeoDataFrame(
        records, geometry=[Point(float(r[lon_key]), float(r[lat_key])) for r in records], crs=crs
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite immutable GeoParquet: {output}")
    frame.to_parquet(output, index=False)
