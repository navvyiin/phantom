"""Checksummed, version-aware provenance manifests and idempotent stage keys."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable


def sha256_file(path: str | Path, chunk_size: int = 1024*1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(payload: Any) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(data).hexdigest()


def stage_fingerprint(stage_name: str, input_checksums: dict[str, str], config: dict[str, Any], *, code_version: str, model_version: str | None = None) -> str:
    if not stage_name or not code_version:
        raise ValueError("stage_name and code_version are required")
    return canonical_hash({"stage": stage_name, "input_checksums": input_checksums, "config": config, "code_version": code_version, "model_version": model_version})


@dataclass(frozen=True)
class SceneManifestEntry:
    scene_id: str
    source_uri: str
    acquisition_datetime: str
    checksum_sha256: str
    licence_or_terms: str
    product_type: str
    processing_version: str
    config_hash: str
    split: str | None = None

    def validate(self) -> None:
        if not self.scene_id or not self.source_uri or not self.acquisition_datetime or not self.checksum_sha256:
            raise ValueError("scene_id, source_uri, acquisition_datetime and checksum are required")
        if self.split not in {None, "train", "calibration", "validation", "test"}:
            raise ValueError("split must be train/calibration/validation/test or None")


class ManifestStore:
    """Atomic JSON manifest indexed by a stable record id; repeat writes are idempotent."""
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _read(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Manifest file must contain a JSON object")
        return payload

    def upsert(self, record_id: str, record: dict[str, Any]) -> bool:
        """Return True only if a record changed; use atomic replace to avoid partial JSON."""
        if not record_id:
            raise ValueError("record_id is required")
        current = self._read()
        candidate = dict(record)
        candidate.setdefault("updated_at_utc", datetime.now(timezone.utc).isoformat())
        previous = current.get(record_id)
        # stable comparison excludes wall-clock-only updated_at field
        compare_candidate = {k:v for k,v in candidate.items() if k != "updated_at_utc"}
        compare_previous = {k:v for k,v in (previous or {}).items() if k != "updated_at_utc"}
        if previous is not None and compare_candidate == compare_previous:
            return False
        current[record_id] = candidate
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(current, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)
        return True
