"""Prefect orchestration wrapper for a configured PHANTOM scene pipeline."""
from __future__ import annotations
from typing import Any, Callable

try:
    from prefect import flow, task
except ImportError as exc:  # pragma: no cover
    raise ImportError("Install phantom-maritime-intelligence[orchestration] to use Prefect") from exc


@task(retries=2, retry_delay_seconds=5)
def run_named_stage(stage_name: str, stage_callable: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke an idempotent project stage; the supplied stage callable handles cache keys."""
    return stage_callable(*args, **kwargs)


@flow(name="phantom-scene-pipeline", log_prints=True)
def phantom_scene_flow(scene_record: dict[str, Any], stages: dict[str, Callable[..., Any]]) -> dict[str, Any]:
    """Run ordered stages. Every configured callable must be idempotent and write lineage."""
    required = ["validate_scene", "calibrate_geocode", "tile", "detect", "uncertainty_fdr", "ais_fusion", "spatial_analytics", "persist", "trigger_alert", "generate_brief"]
    missing = [stage for stage in required if stage not in stages]
    if missing: raise ValueError(f"Missing mandatory pipeline stages: {missing}")
    context: dict[str, Any] = {"scene": scene_record}
    for name in required:
        context[name] = run_named_stage(name, stages[name], context)
    return context
