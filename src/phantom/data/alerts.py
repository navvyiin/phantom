"""Evidence-driven, idempotent alert generation for completed PHANTOM scene runs.

Alerts identify detections or statistical anomalies for analyst review. They do
not infer intent or label a candidate unlawful. Delivery integrations should
consume the JSONL outbox and implement their own retry/authentication policies.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class AlertPolicy:
    version: str = "v1"
    minimum_detection_score: float = 0.5
    dark_posterior_threshold: float = 0.8
    anomaly_q_threshold: float = 0.05

    def __post_init__(self) -> None:
        for name in ("minimum_detection_score", "dark_posterior_threshold", "anomaly_q_threshold"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1]")
        if not self.version.strip():
            raise ValueError("policy version must not be empty")


def _stable_id(parts: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:24]


def generate_scene_alerts(
    *, scene_id: str, candidates: list[dict[str, Any]],
    anomalies: list[dict[str, Any]] | None = None, pipeline_status: str = "success",
    policy: AlertPolicy = AlertPolicy(),
) -> list[dict[str, Any]]:
    """Create deterministic alert records from calibrated evidence.

    Candidate rows require `detection_id`, `score_calibrated` (or `score`), and
    `dark_posterior`. Anomaly rows require `region_id` and a BH-adjusted `q_value`.
    Invalid/missing scores do not silently trigger high-confidence alerts.
    """
    if not scene_id.strip():
        raise ValueError("scene_id is required")
    events: list[dict[str, Any]] = []

    def add(alert_type: str, subject_id: str, severity: str, evidence: dict[str, Any]) -> None:
        content = {
            "scene_id": scene_id, "alert_type": alert_type, "subject_id": subject_id,
            "severity": severity, "policy_version": policy.version, "evidence": evidence,
        }
        events.append({"alert_id": _stable_id(content), **content})

    for row in candidates:
        detection_id = str(row.get("detection_id", ""))
        if not detection_id:
            continue
        score = row.get("score_calibrated", row.get("score"))
        posterior = row.get("dark_posterior")
        if score is None or posterior is None:
            continue
        score = float(score); posterior = float(posterior)
        if not (0 <= score <= 1 and 0 <= posterior <= 1):
            continue
        if score >= policy.minimum_detection_score and posterior >= policy.dark_posterior_threshold:
            add("candidate_for_analyst_review", detection_id, "high", {
                "score_calibrated": score, "dark_posterior": posterior,
                "ais_status": row.get("ais_status", "unknown"),
                "interpretation": "Evidence-prioritised review candidate; not proof of intent or illegality.",
            })

    for row in anomalies or []:
        region_id = str(row.get("region_id", ""))
        q_value = row.get("q_value")
        if not region_id or q_value is None:
            continue
        q_value = float(q_value)
        if 0 <= q_value <= policy.anomaly_q_threshold:
            add("regional_density_anomaly", region_id, "medium", {
                "q_value": q_value, "observed_count": row.get("observed_count"),
                "expected_count": row.get("expected_count"),
                "null_model": row.get("null_model", "unspecified"),
                "interpretation": "Statistical screening result; verify model assumptions and coverage.",
            })

    if pipeline_status.lower() not in {"success", "completed", "ok"}:
        add("pipeline_failure", "scene_pipeline", "critical", {
            "status": pipeline_status, "interpretation": "Scene pipeline did not complete successfully.",
        })
    return sorted(events, key=lambda item: (item["alert_type"], item["subject_id"], item["alert_id"]))


def write_alert_outbox(alerts: list[dict[str, Any]], outbox_path: str | Path) -> dict[str, int]:
    """Atomically upsert deterministic alert IDs into a JSONL outbox.

    Identical replays do not duplicate alerts. Existing IDs are immutable: the
    same ID with different content raises rather than silently changing evidence.
    """
    path = Path(outbox_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, dict[str, Any]] = {}
    if path.exists():
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                alert_id = str(record["alert_id"])
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ValueError(f"Invalid alert outbox JSONL at line {line_number}") from exc
            if alert_id in existing and existing[alert_id] != record:
                raise ValueError(f"Conflicting duplicate alert ID in outbox: {alert_id}")
            existing[alert_id] = record

    added = 0
    for alert in alerts:
        if "alert_id" not in alert:
            raise ValueError("Every alert requires alert_id")
        alert_id = str(alert["alert_id"])
        old = existing.get(alert_id)
        if old is not None and old != alert:
            raise ValueError(f"Alert ID {alert_id} already exists with different content")
        if old is None:
            existing[alert_id] = alert
            added += 1

    temp = path.with_suffix(path.suffix + ".tmp")
    payload = "".join(json.dumps(existing[key], sort_keys=True, default=str) + "\n" for key in sorted(existing))
    temp.write_text(payload, encoding="utf-8")
    os.replace(temp, path)
    return {"added": added, "total": len(existing), "replayed": len(alerts) - added}


def dispatch_new_alerts(alerts: list[dict[str, Any]], notifier: Callable[[dict[str, Any]], Any] | None = None) -> int:
    """Hand new alert records to a caller-supplied notifier; no credentials assumed."""
    if notifier is None:
        return 0
    sent = 0
    for alert in alerts:
        notifier(alert)
        sent += 1
    return sent
