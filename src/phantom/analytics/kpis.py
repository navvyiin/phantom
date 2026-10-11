"""Canonical definitions for PHANTOM monitoring KPIs."""
from __future__ import annotations
import numpy as np


def compute_scene_kpis(*, n_detections: int, n_dark_flags: int, n_false_positives: int, searched_area_km2: float, processing_started_epoch: float, processing_finished_epoch: float, acquisition_end_epoch: float | None = None) -> dict[str, float | int]:
    if min(n_detections,n_dark_flags,n_false_positives) < 0 or n_dark_flags > n_detections or searched_area_km2 <= 0 or processing_finished_epoch < processing_started_epoch:
        raise ValueError("Invalid counts, area or timestamps")
    result: dict[str,float|int] = {"n_detections": n_detections, "n_dark_flags": n_dark_flags, "dark_vessel_ratio": n_dark_flags/n_detections if n_detections else 0.0, "false_alarms_per_100_km2": n_false_positives*100.0/searched_area_km2, "processing_latency_seconds": processing_finished_epoch-processing_started_epoch}
    if acquisition_end_epoch is not None:
        result["detection_latency_from_acquisition_end_seconds"] = processing_finished_epoch-acquisition_end_epoch
    return result
