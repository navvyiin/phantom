"""Deterministic, idempotent processing-stage runner with output provenance."""
from __future__ import annotations
from pathlib import Path
from typing import Callable, Any
import json
import os
import tempfile
from phantom.data.manifest import sha256_file, stage_fingerprint


def run_idempotent_stage(stage_name: str, input_paths: list[str | Path], output_path: str | Path, config: dict[str, Any], processor: Callable[[list[Path], Path, dict[str, Any]], None], *, code_version: str, model_version: str | None = None) -> dict[str, Any]:
    """Run processor once per input/config/model fingerprint and write atomically.

    Processor contract: processor(inputs, temporary_output_path, config) must
    create the temporary output. Identical requests return cached=True if both
    output and matching sidecar metadata exist.
    """
    inputs = [Path(p) for p in input_paths]; output = Path(output_path)
    missing = [str(p) for p in inputs if not p.is_file()]
    if missing: raise FileNotFoundError(f"Missing stage inputs: {missing}")
    checksums = {str(p.resolve()): sha256_file(p) for p in inputs}
    key = stage_fingerprint(stage_name, checksums, config, code_version=code_version, model_version=model_version)
    metadata_path = output.with_suffix(output.suffix + ".phantom.json")
    if output.exists() and metadata_path.exists():
        try: metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError): metadata = {}
        if metadata.get("stage_fingerprint") == key and metadata.get("output_sha256") == sha256_file(output):
            return {**metadata, "cached": True}
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent)
    os.close(fd); tmp_output = Path(tmp_name)
    try:
        processor(inputs, tmp_output, config)
        if not tmp_output.exists() or not tmp_output.is_file():
            raise RuntimeError("Processor did not create the requested temporary output file")
        os.replace(tmp_output, output)
        metadata = {"stage_name": stage_name, "stage_fingerprint": key, "input_checksums": checksums, "config": config, "code_version": code_version, "model_version": model_version, "output_path": str(output.resolve()), "output_sha256": sha256_file(output), "cached": False}
        tmp_meta = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
        tmp_meta.write_text(json.dumps(metadata, indent=2, sort_keys=True, default=str), encoding="utf-8")
        os.replace(tmp_meta, metadata_path)
        return metadata
    finally:
        tmp_output.unlink(missing_ok=True)
