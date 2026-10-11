"""Typed database/analytics tools for an LLM planner. Tools are deterministic functions."""
from __future__ import annotations
from datetime import datetime, timezone
from typing import Any, Literal, Protocol
import hashlib
import json
from pydantic import BaseModel, Field, model_validator


class DetectionQuery(BaseModel):
    min_lon: float = Field(ge=-180, le=180)
    min_lat: float = Field(ge=-90, le=90)
    max_lon: float = Field(ge=-180, le=180)
    max_lat: float = Field(ge=-90, le=90)
    start_time: datetime | None = None
    end_time: datetime | None = None
    min_length_m: float | None = Field(default=None, ge=0)
    max_length_m: float | None = Field(default=None, ge=0)
    min_score: float = Field(default=0, ge=0, le=1)
    limit: int = Field(default=100, ge=1, le=10000)
    scene_id: str | None = None
    sort_by: Literal["acquired_at", "score", "length"] = "acquired_at"
    descending: bool = True

    @model_validator(mode="after")
    def check_ranges(self) -> "DetectionQuery":
        if self.min_lon > self.max_lon or self.min_lat > self.max_lat: raise ValueError("Bounding-box minima must not exceed maxima")
        if self.start_time and self.end_time and self.start_time > self.end_time: raise ValueError("start_time must not exceed end_time")
        if self.min_length_m is not None and self.max_length_m is not None and self.min_length_m > self.max_length_m: raise ValueError("min_length_m must not exceed max_length_m")
        return self


class ToolOutput(BaseModel):
    tool_name: str
    result_id: str
    data: dict[str, Any]
    units: dict[str, str] = Field(default_factory=dict)
    source_tables: list[str] = Field(default_factory=list)
    query_timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class QueryStore(Protocol):
    def query_detections(self, **kwargs: Any) -> list[dict[str, Any]]: ...


def detections_by_region(store: QueryStore, query: DetectionQuery) -> ToolOutput:
    kwargs = dict(
        min_lon=query.min_lon, min_lat=query.min_lat, max_lon=query.max_lon, max_lat=query.max_lat,
        start_time=query.start_time.isoformat() if query.start_time else None,
        end_time=query.end_time.isoformat() if query.end_time else None,
        min_length_m=query.min_length_m, max_length_m=query.max_length_m,
        min_score=query.min_score, limit=query.limit, scene_id=query.scene_id,
        sort_by=query.sort_by, descending=query.descending,
    )
    rows = store.query_detections(**kwargs)
    query_digest = hashlib.sha256(json.dumps(kwargs, sort_keys=True, default=str).encode()).hexdigest()[:12]
    return ToolOutput(tool_name="detections_by_region", result_id=f"detections:{query_digest}", data={"count": len(rows), "detections": rows, "query": kwargs}, units={"length_m":"m","lon":"degrees_east","lat":"degrees_north"}, source_tables=["detections"])


def fetch_ais_track(store_connection: Any, track_id: str, *, start_time: str | None = None, end_time: str | None = None) -> ToolOutput:
    """Fetch a track from DuckDB using parameterised SQL."""
    if not track_id or len(track_id) > 128: raise ValueError("track_id is required and must be <=128 characters")
    query = "SELECT track_id,timestamp,lon,lat,sog_knots,cog_degrees,message_source,reception_region,position_covariance_json FROM ais_tracks WHERE track_id = ?"
    params: list[Any] = [track_id]
    if start_time: query += " AND timestamp >= ?"; params.append(start_time)
    if end_time: query += " AND timestamp <= ?"; params.append(end_time)
    query += " ORDER BY timestamp"
    rows = store_connection.execute(query, params).fetchdf().to_dict(orient="records")
    query_digest = hashlib.sha256(json.dumps([track_id, start_time, end_time]).encode()).hexdigest()[:12]
    return ToolOutput(tool_name="fetch_ais_track", result_id=f"ais:{query_digest}", data={"track_id":track_id,"message_count":len(rows),"positions":rows,"start_time":start_time,"end_time":end_time}, units={"lon":"degrees_east","lat":"degrees_north","sog_knots":"knots"}, source_tables=["ais_tracks"])


def dark_posterior_tool(*, calibrated_vessel_probability: float, prior_dark_probability: float, ais_coverage_reliability: float, has_ais_match: bool, false_match_probability: float = 0.01) -> ToolOutput:
    """Compute a transparent posterior from explicit evidence (for tests/offline analysis only).

    Do not expose this raw-parameter helper directly as an LLM tool: an LLM must
    fetch these values from a stored detection/calibration record first.
    """
    from phantom.fusion.association import dark_vessel_probability
    posterior = dark_vessel_probability(calibrated_vessel_probability=calibrated_vessel_probability, prior_dark_probability=prior_dark_probability, ais_coverage_reliability=ais_coverage_reliability, has_ais_match=has_ais_match, false_match_probability=false_match_probability)
    return ToolOutput(tool_name="dark_posterior", result_id="dark-posterior:explicit-input", data={"dark_posterior":posterior,"has_ais_match":has_ais_match,"calibrated_vessel_probability":calibrated_vessel_probability,"prior_dark_probability":prior_dark_probability,"ais_coverage_reliability":ais_coverage_reliability,"false_match_probability":false_match_probability,"interpretation":"model output under supplied assumptions, not proof of illegal activity"}, units={"dark_posterior":"probability"}, source_tables=[])


def compare_passes(store: Any, previous_scene_id: str, current_scene_id: str) -> ToolOutput:
    """Compare two database-backed scene counts; the model supplies IDs, not counts."""
    if not previous_scene_id or not current_scene_id:
        raise ValueError("Both scene IDs are required")
    conn = store.connection if hasattr(store,"connection") else store
    rows = conn.execute("SELECT scene_id, COUNT(*) AS detection_count FROM detections WHERE scene_id IN (?, ?) GROUP BY scene_id", [previous_scene_id,current_scene_id]).fetchall()
    counts = {str(scene):int(count) for scene,count in rows}
    if previous_scene_id not in counts or current_scene_id not in counts:
        raise ValueError("One or both scene IDs have no stored detections; cannot silently assume a zero count")
    from phantom.analytics.temporal import compare_pass_counts
    result = compare_pass_counts([counts[previous_scene_id]], [counts[current_scene_id]])
    result.update({"previous_scene_id":previous_scene_id,"current_scene_id":current_scene_id,"previous_count":counts[previous_scene_id],"current_count":counts[current_scene_id]})
    return ToolOutput(tool_name="compare_passes", result_id=f"pass-compare:{previous_scene_id}:{current_scene_id}", data=result, units={"count":"detections"}, source_tables=["detections"])


def stored_dark_posterior(store: Any, detection_id: str) -> ToolOutput:
    """Return a precomputed, versioned posterior tied to a persisted detection row."""
    if not detection_id or len(detection_id)>128: raise ValueError("detection_id is required and must be <=128 characters")
    conn = store.connection if hasattr(store,"connection") else store
    frame = conn.execute("SELECT detection_id,scene_id,acquired_at,score_calibrated,ais_match,association_probability,ais_coverage_reliability,dark_posterior,model_version,processing_run_id FROM detections WHERE detection_id = ?",[detection_id]).fetchdf()
    rows = frame.to_dict(orient="records")
    if len(rows)!=1: raise ValueError("Detection id was not found exactly once")
    row=rows[0]
    if row.get("dark_posterior") is None: raise ValueError("Stored dark posterior is not available for this detection")
    return ToolOutput(tool_name="dark_posterior", result_id=f"dark-posterior:{detection_id}:{row.get('processing_run_id')}", data={**row,"interpretation":"stored calibrated model posterior under the saved assumptions; not proof of illegal activity"}, units={"dark_posterior":"probability","score_calibrated":"probability","association_probability":"probability","ais_coverage_reliability":"probability"}, source_tables=["detections"])


def compute_density_tool(store: Any, *, min_lon: float, min_lat: float, max_lon: float, max_lat: float, bandwidth_m: float=5000.0, start_time: str | None=None, end_time: str | None=None) -> ToolOutput:
    """Compute a density summary from stored points in a metric projected CRS."""
    if bandwidth_m<=0: raise ValueError("bandwidth_m must be positive")
    rows=store.query_detections(min_lon=min_lon,min_lat=min_lat,max_lon=max_lon,max_lat=max_lat,start_time=start_time,end_time=end_time,min_score=0.0,limit=100000)
    if len(rows)<2: raise ValueError("At least two stored detections are required for density estimation")
    try:
        from pyproj import CRS, Transformer
    except ImportError as exc: raise ImportError("Metric density projection requires the geo extra") from exc
    lon0=(min_lon+max_lon)/2; lat0=(min_lat+max_lat)/2
    # Select UTM zone for compact regions; caller should split very wide regions.
    zone=int((lon0+180)//6)+1; epsg=(32600+zone) if lat0>=0 else (32700+zone)
    transformer=Transformer.from_crs("EPSG:4326",CRS.from_epsg(epsg),always_xy=True)
    xs,ys=transformer.transform([float(r["lon"]) for r in rows],[float(r["lat"]) for r in rows])
    from phantom.analytics.spatial import gaussian_kde_surface
    import numpy as np
    xgrid=np.linspace(min(xs),max(xs),32); ygrid=np.linspace(min(ys),max(ys),32)
    surface=gaussian_kde_surface(np.column_stack((xs,ys)),xgrid,ygrid,bandwidth_m)
    data={"count":len(rows),"bandwidth_m":bandwidth_m,"max_density_per_m2":float(surface.max()),"mean_density_per_m2":float(surface.mean()),"projected_crs":f"EPSG:{epsg}","bbox_lonlat":[min_lon,min_lat,max_lon,max_lat]}
    query_digest = hashlib.sha256(json.dumps([min_lon, min_lat, max_lon, max_lat, bandwidth_m, start_time, end_time], sort_keys=True).encode()).hexdigest()[:12]
    return ToolOutput(tool_name="compute_density",result_id=f"density:{query_digest}",data=data,units={"max_density_per_m2":"detections/m²","mean_density_per_m2":"detections/m²","bandwidth_m":"m"},source_tables=["detections"])



def _spherical_rectangle_area_km2(min_lon: float, min_lat: float, max_lon: float, max_lat: float) -> float:
    """Spherical rectangle area approximation, suitable for local diagnostic baselines."""
    import math
    radius_km = 6371.0088
    return radius_km**2 * math.radians(max_lon-min_lon) * (math.sin(math.radians(max_lat))-math.sin(math.radians(min_lat)))


def regional_anomaly_tool(store: Any, *, min_lon: float, min_lat: float, max_lon: float, max_lat: float, scene_id: str) -> ToolOutput:
    """Test a regional count against a homogeneous scene-envelope Poisson null.

    This is an explicit baseline, not a complete traffic/coverage model. It must
    be replaced or stratified where lanes, coastline, sea state or AIS reception
    make the spatial intensity inhomogeneous.
    """
    if not (-180 <= min_lon < max_lon <= 180 and -90 <= min_lat < max_lat <= 90):
        raise ValueError("Invalid anomaly bounding box")
    if not scene_id:
        raise ValueError("scene_id is required")
    conn = store.connection if hasattr(store, "connection") else store
    stats = conn.execute(
        "SELECT COUNT(*), MIN(lon), MIN(lat), MAX(lon), MAX(lat) FROM detections WHERE scene_id = ?", [scene_id]
    ).fetchone()
    if not stats or stats[0] == 0 or any(value is None for value in stats[1:]):
        raise ValueError("The scene needs stored detections to estimate its background intensity")
    n_total = int(stats[0]); env = [float(v) for v in stats[1:]]
    env_area = _spherical_rectangle_area_km2(*env)
    region_area = _spherical_rectangle_area_km2(min_lon, min_lat, max_lon, max_lat)
    if env_area <= 0 or region_area <= 0:
        raise ValueError("Scene envelope and query region must have positive area")
    rows = store.query_detections(
        min_lon=min_lon, min_lat=min_lat, max_lon=max_lon, max_lat=max_lat,
        scene_id=scene_id, min_score=0.0, limit=100000,
    )
    from phantom.fusion.poisson import poisson_count_pvalue
    observed = len(rows); intensity = n_total/env_area; expected = intensity*region_area
    pvalue = poisson_count_pvalue(observed, expected, alternative="greater")
    query = {"scene_id":scene_id,"min_lon":min_lon,"min_lat":min_lat,"max_lon":max_lon,"max_lat":max_lat}
    digest = hashlib.sha256(json.dumps(query,sort_keys=True).encode()).hexdigest()[:12]
    return ToolOutput(
        tool_name="regional_anomaly", result_id=f"anomaly:{scene_id}:{digest}",
        data={"scene_id":scene_id,"observed_count":observed,"expected_count":expected,
              "background_intensity_per_km2":intensity,"upper_tail_p_value":pvalue,
              "scene_envelope_area_km2":env_area,"query_area_km2":region_area,
              "null_model":"homogeneous Poisson process over the detection-derived scene envelope",
              "limitations":"This baseline ignores traffic lanes and inhomogeneous coverage; interpret as a screening statistic."},
        units={"observed_count":"detections","expected_count":"detections","background_intensity_per_km2":"detections/km²","upper_tail_p_value":"probability","scene_envelope_area_km2":"km²","query_area_km2":"km²"},
        source_tables=["detections"],
    )


def handlers_for_store(store: Any) -> dict[str, Any]:
    """Bind safe tool handlers to a configured data store."""
    def query_handler(**kwargs: Any) -> dict[str, Any]:
        return detections_by_region(store,DetectionQuery(**kwargs)).model_dump(mode="json")
    def track_handler(track_id: str,start_time: str | None=None,end_time: str | None=None) -> dict[str, Any]:
        return fetch_ais_track(store.connection if hasattr(store,"connection") else store,track_id,start_time=start_time,end_time=end_time).model_dump(mode="json")
    def pass_handler(previous_scene_id: str,current_scene_id: str) -> dict[str, Any]:
        return compare_passes(store,previous_scene_id,current_scene_id).model_dump(mode="json")
    def posterior_handler(detection_id: str) -> dict[str, Any]:
        return stored_dark_posterior(store,detection_id).model_dump(mode="json")
    def density_handler(**kwargs: Any) -> dict[str, Any]:
        return compute_density_tool(store,**kwargs).model_dump(mode="json")
    def anomaly_handler(**kwargs: Any) -> dict[str, Any]:
        return regional_anomaly_tool(store,**kwargs).model_dump(mode="json")
    return {"detections_by_region":query_handler,"fetch_ais_track":track_handler,"compare_passes":pass_handler,"dark_posterior":posterior_handler,"compute_density":density_handler,"regional_anomaly":anomaly_handler}
